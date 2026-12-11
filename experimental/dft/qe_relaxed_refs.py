"""Independent zero-pressure DFT references, following the full signed grid.

Two declared starts per material; unconstrained BFGS cell/ionic relaxation;
fresh SCF and independent XML/text/ASE replay; finer cutoff and k-mesh probes.
No changes to registered grid jobs, model weights or magnetic conventions.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import ase
from ase import units
from ase.io import read as ase_read
import ase.io.espresso as espresso
import numpy as np

import qe_identity_reference as ref

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/qe_relaxed_references_20261117'
GRID = ROOT/'results/qe_distortion_grid_20261117'
PREFLIGHT = ROOT/'results/qe_relaxed_reference_preflight_20261117.json'
BRANCHES = ['grid_minimum', 'cubic_rattle']


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())


def write(p, data):
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n'); tmp.replace(p)


def plan_starts(jobs, predictions, seed, sigma):
    if len(jobs) != 17 or len({j['key'] for j in jobs}) != 17 or set(predictions) != {j['key'] for j in jobs}:
        raise ValueError('Start selection requires all 17 signed-grid structures')
    if not all(np.isfinite(p['energy_total_eV']) for p in predictions.values()):
        raise ValueError('Nonfinite grid energy')
    zero = [j for j in jobs if len(j['aliases']) == 4 and all(a['amplitude'] == 0 for a in j['aliases'])]
    if len(zero) != 1: raise ValueError('Ambiguous cubic grid reference')
    minimum = min(jobs, key=lambda j:(predictions[j['key']]['energy_total_eV'], j['key']))
    specs = []
    for branch, job in zip(BRANCHES, [minimum, zero[0]]):
        value = dict(job['structure'], initial_magnetic_moments_muB=job['initial_magnetic_moments_muB'])
        atoms = ref.from_record(value)
        if atoms.numbers.tolist() != zero[0]['structure']['numbers']:
            raise ValueError('Grid atom identity differs between modes')
        if value['initial_magnetic_moments_muB'] != zero[0]['initial_magnetic_moments_muB']:
            raise ValueError('Grid spin identities differ between modes')
        if branch == 'cubic_rattle':
            displacement = np.random.default_rng(seed).normal(0., sigma, size=(len(atoms), 3))
            atoms.positions += displacement-displacement.mean(axis=0)
        specs.append(dict(branch=branch, source_grid_key=job['key'], structure=ref.record(atoms)))
    return specs


def select_reference(outcomes):
    if len(outcomes) != 2 or {r['branch'] for r in outcomes} != set(BRANCHES):
        raise ValueError('Both registered branches are required')
    if not all(r['passed'] and r['magnetic_audit']['passed'] and r['stationarity']['passed'] for r in outcomes):
        raise ValueError('A failed branch cannot be silently excluded from reference selection')
    if not all(np.isfinite(r['prediction']['energy_total_eV']) for r in outcomes):
        raise ValueError('Nonfinite reference energy')
    return min(outcomes, key=lambda r:(r['prediction']['energy_total_eV'], r['branch']))


def compare_convergence(base, probe, n, limits):
    changes = dict(absolute_energy_eV_per_atom=abs(base['energy_total_eV']-probe['energy_total_eV'])/n,
        force_max_component_eV_per_A=float(np.max(abs(np.asarray(base['forces_eV_per_A'])-probe['forces_eV_per_A']))),
        stress_max_component_GPa=float(np.max(abs(np.asarray(base['stress_tension_positive_GPa'])-probe['stress_tension_positive_GPa']))))
    return dict(changes=changes, thresholds={k:limits[k] for k in changes},
                passed=all(v <= limits[k] for k,v in changes.items()))


def verify(protocol):
    import qe_distortion_grid as grid
    if sha(GRID/'protocol.json') != protocol['grid_protocol_sha256']:
        raise ValueError('Parent grid protocol changed')
    if sha(PREFLIGHT) != protocol['preflight_sha256']: raise ValueError('Reference IO preflight changed')
    grid.verify_registered(read(GRID/'protocol.json'))
    for name, digest in protocol['scripts_sha256'].items():
        if sha(Path(__file__).with_name(name)) != digest: raise ValueError('Registered source changed: '+name)
    if ase.__version__ != protocol['ase_version'] or np.__version__ != protocol['numpy_version']:
        raise ValueError('Numerical environment changed')
    if sha(Path(espresso.__file__)) != protocol['ase_espresso_sha256']:
        raise ValueError('ASE input/output implementation changed')


def register():
    import qe_distortion_grid as grid
    if OUT.exists(): raise FileExistsError('Relaxation protocol already exists; retain it')
    parent = read(GRID/'protocol.json'); grid.verify_registered(parent)
    preflight = read(PREFLIGHT)
    if preflight['test_exit_code'] != 0 or {r['system'] for r in preflight['actual_SCF_replays']} != set(parent['profiles']):
        raise ValueError('Require tests and actual XML/text/ASE replay of all three materials')
    if not all(r['passed'] for r in preflight['actual_SCF_replays']): raise ValueError('Failed reference replay')
    for name,digest in preflight['scripts_sha256'].items():
        if sha(Path(__file__).with_name(name)) != digest: raise ValueError('Preflight source changed')
    levels = {}; roundtrips = []
    for system, jobs in parent['jobs'].items():
        level = jobs[0]['level']
        if any(j['level'] != level for j in jobs) or level['name'] != 'cut2_k4':
            raise ValueError('Expected uniform highest-setting parent grid')
        levels[system] = dict(base=level,
            higher_cutoff=dict(name='cut_plus20pct_k4', ecutwfc_Ry=level['ecutwfc_Ry']*1.2,
                ecutrho_Ry=level['ecutrho_Ry']*1.2, kmesh=level['kmesh']),
            denser_kmesh=dict(name='cut2_k5', ecutwfc_Ry=level['ecutwfc_Ry'], ecutrho_Ry=level['ecutrho_Ry'], kmesh=[5]*3))
        metadata = read(grid.core.PSEUDO/f"SSSP_1.3.0_{parent['profiles'][system]['functional']}_efficiency.json")
        # Exercise every possible geometry before outcomes choose a start.
        for job in jobs:
            atoms = ref.from_record(dict(job['structure'], initial_magnetic_moments_muB=job['initial_magnetic_moments_muB']))
            for stage in ['vc-relax', 'scf']:
                text, identity, data = ref.make_input(atoms, parent['profiles'][system], level,
                    OUT/system/'preflight', metadata, grid.core.PSEUDO, stage)
                roundtrips.append(dict(system=system, grid_key=job['key'], stage=stage,
                    input_sha256=hashlib.sha256(text.encode()).hexdigest(), identity=identity, passed=True))
    sources = sorted(set(grid.SOURCES + [Path(__file__).name, 'qe_identity_reference.py', 'test_qe_relaxed_references.py']))
    protocol = dict(registered_at_utc=now(), grid_protocol_sha256=sha(GRID/'protocol.json'), preflight_sha256=sha(PREFLIGHT),
        profiles=parent['profiles'], levels=levels, branches=BRANCHES, rattle_seed=74291, rattle_sigma_A=.01,
        selection='First start: minimum fresh-replayed total energy among all 17 complete signed grid geometries; exact ties by grid key. Second: cubic zero geometry plus fixed Gaussian rattle on all atoms with mean displacement removed. After both branches pass, choose lower fresh-SCF energy; exact ties by branch name.',
        dependency='Wait for actual per-material grid worker to exit, then verify all 17 input/output/receipt hashes and independently replay energies, forces, stress and final magnetic order. Re-audit parent cutoff/kmesh convergence.',
        optimization=dict(method='QE vc-relax BFGS ions and cell', space_group_constraints=False,
            nosym=True, noinv=True, cell_dofree='all', pressure_kbar=0., pressure_convergence_kbar=.1,
            force_convergence_Ry_per_Bohr=2e-5, energy_convergence_Ry=1e-8, maximum_ionic_steps=200,
            SCF_convergence_Ry=1e-10, maximum_electronic_steps=200),
        acceptance=ref.LIMITS, convergence_thresholds=parent['convergence_thresholds'],
        units='E/F/S use the existing ASE CODATA-2006 reporting convention. XML geometry uses the QE 7.5 internal Bohr-to-angstrom constant 0.529177210903 to reverse the actual input conversion exactly.',
        verification='Require explicit BFGS success, XML electronic and ionic convergence, matching printed/XML geometry and preserved magnetic species. Fresh from-scratch SCF after each relaxation must independently match XML/text/ASE E/F/S and pass the full force-vector and stress-tensor limits. Selected geometry additionally gets +20% cutoffs and 5x5x5 k-mesh SCFs; both must pass E/F/S convergence, magnetic and stationarity gates.',
        cpu_only=True, mpi_ranks_per_case=1, openmp_threads_per_worker=8, maximum_seconds_per_case=86400,
        recovery='No automatic restart, threshold relaxation or dropping failed starts. Preserve incomplete raw outputs; diagnose actual process before a separately recorded continuation.',
        phonon_route=dict(method='Finite displacements with unchanged ortho-atomic projectors',
            reason='QE 7.5 PH phq_readin rejects Hubbard_projectors other than atomic. Switching projectors changes the reference Hamiltonian.',
            source='https://github.com/QEF/q-e/blob/qe-7.5/PHonon/PH/phq_readin.f90#L760-L778'),
        scope='Independent zero-pressure local stationary references for the three specified collinear/nonspin energy surfaces. Two starts are not a global-minimum or magnetic-ground-state search. No phonon, spin-transition, or thermal stability claim before separate checks.',
        ase_version=ase.__version__, numpy_version=np.__version__, ase_espresso_sha256=sha(Path(espresso.__file__)),
        scripts_sha256={n:sha(Path(__file__).with_name(n)) for n in sources},
        documentation=['https://www.quantum-espresso.org/Doc/INPUT_PW.html',
                       'https://github.com/QEF/q-e/blob/qe-7.5/Modules/bfgs_module.f90#L1095-L1148',
                       'https://github.com/QEF/q-e/blob/qe-7.5/Modules/constants.f90',
                       'https://github.com/QEF/q-e/blob/qe-7.5/PW/src/pw_restart_new.f90'])
    OUT.mkdir(); write(OUT/'protocol.json', protocol)
    write(OUT/'input_roundtrip_audit.json', dict(cases=roundtrips, passed=True))
    for system in parent['profiles']: (OUT/system).mkdir()
    print(json.dumps(dict(registered=True, systems=3, relaxation_starts=6, input_roundtrips=len(roundtrips), protocol_sha256=sha(OUT/'protocol.json'))))


def audit_grid(system):
    import qe_distortion_grid as grid
    from continue_qe_distortion_convergence import decode
    parent = read(GRID/'protocol.json'); proof = grid.audit_dependency(system, parent)
    finish = read(GRID/system/'completed.json'); jobs = parent['jobs'][system]
    if (finish['protocol_sha256'] != sha(GRID/'protocol.json') or finish['unique_structures'] != 17
            or finish['mode_points'] != 20 or set(finish['results_sha256']) != {j['key'] for j in jobs}
            or sha(GRID/system/'convergence_gate.json') != finish['convergence_gate_sha256']):
        raise ValueError('Grid completion coverage or convergence receipt differs')
    predictions = {}
    for job in jobs:
        base = GRID/system/job['key']; receipt = read(base/'completed.json')
        if (sha(base/'completed.json') != finish['results_sha256'][job['key']] or not receipt['passed']
                or receipt['protocol_sha256'] != sha(GRID/'protocol.json')
                or sha(base/'input.in') != job['input_sha256'] or receipt['input_sha256'] != job['input_sha256']
                or sha(ROOT/receipt['output_path']) != receipt['output_sha256']):
            raise ValueError('Grid case failed or changed')
        replay = decode(ROOT/receipt['output_path'], job, system)
        if not replay['magnetic_audit']['passed']: raise ValueError('Wrong grid magnetic state')
        predictions[job['key']] = replay['prediction']
    return predictions, dict(checked_at_utc=now(), passed=True, grid_completion_sha256=sha(GRID/system/'completed.json'),
                            convergence_replay=proof, predictions=predictions)


def decode_reference(output, xml_path, identity, profile, expected_atoms, relaxation):
    from qe_reference_io import parse_total_output
    text = output.read_text(); ref.assert_scf_finished(text)
    if relaxation:
        atoms, prediction = ref.final_geometry(text, xml_path, identity)
    else:
        atoms, labels, prediction = ref.parse_xml(xml_path)
        ref.assert_identity(atoms, labels, identity)
        np.testing.assert_allclose(atoms.positions, expected_atoms.positions, rtol=0, atol=1e-8)
        np.testing.assert_allclose(atoms.cell.array, expected_atoms.cell.array, rtol=0, atol=1e-8)
    printed = parse_total_output(text, len(atoms))
    tolerances = ref.printed_tolerances(text, len(atoms))
    independent = ase_read(output, format='espresso-out')
    for candidate in [printed, dict(energy_total_eV=independent.get_potential_energy(),
        forces_eV_per_A=independent.get_forces(), stress_tension_positive_GPa=independent.get_stress(voigt=False)/units.GPa)]:
        for key, tolerance in tolerances.items():
            np.testing.assert_allclose(candidate[key], prediction[key], rtol=0, atol=tolerance)
    magnetic = ref.audit_spin(text, identity, profile)
    if not magnetic['passed']: raise ValueError('Relaxed/displaced SCF changed the requested magnetic order')
    return dict(structure=ref.record(atoms), prediction=prediction, magnetic_audit=magnetic,
                independent_XML_text_ASE_EFS_agreement=True, XML_print_serialization_tolerances=tolerances)


def run_case(system, name, atoms, level, calculation, protocol):
    import qe_distortion_convergence as core
    verify(protocol)
    base = OUT/system/name; base.mkdir(parents=True, exist_ok=True)
    metadata = read(core.PSEUDO/f"SSSP_1.3.0_{protocol['profiles'][system]['functional']}_efficiency.json")
    text, identity, data = ref.make_input(atoms, protocol['profiles'][system], level, base, metadata, core.PSEUDO, calculation)
    input_path = base/'input.in'; xml = base/'scratch/reference.save/data-file-schema.xml'
    manifest = dict(identity=identity, input_data=data, level=level, structure=ref.record(atoms),
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), protocol_sha256=sha(OUT/'protocol.json'))
    if input_path.exists():
        if input_path.read_text() != text or read(base/'input_manifest.json') != manifest:
            raise ValueError('Prepared case input or identity manifest changed')
    else:
        input_path.write_text(text); (base/'scratch').mkdir()
        write(base/'input_manifest.json', manifest)
    if (base/'completed.json').exists():
        result = read(base/'completed.json')
        if not result['passed'] or any(sha(base/k) != v for k,v in result['artifacts_sha256'].items()):
            raise ValueError('Previous case failed or changed')
        decoded = decode_reference(base/'pw.out', xml, identity, protocol['profiles'][system], atoms, calculation == 'vc-relax')
        return dict(result, **decoded)
    if (base/'pw.out').exists(): raise FileExistsError('Partial QE case retained; inspect its actual process before recovery')
    env = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['PATH'] = str(core.QE/'bin')+os.pathsep+env['PATH']
    command = [str(core.QE/'bin/pw.x'), '-in', str(input_path)]; start = time.time()
    write(OUT/system/'status.json', dict(phase=calculation, case=name, pid=os.getpid(), at_utc=now()))
    with (base/'pw.out').open('xb') as log:
        child = subprocess.Popen(command, cwd=base, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(base/'process.json', dict(pid=child.pid, worker_pid=os.getpid(), command=command, at_utc=now()))
        code = child.wait()
    result = dict(exit_code=code, seconds=time.time()-start, identity=identity,
        protocol_sha256=sha(OUT/'protocol.json'), artifacts_sha256={k:sha(base/k) for k in
          ['input.in', 'input_manifest.json', 'pw.out', 'scratch/reference.save/data-file-schema.xml'] if (base/k).exists()})
    try:
        if code != 0: raise ValueError('QE returned nonzero exit code: '+str(code))
        result.update(decode_reference(base/'pw.out', xml, identity, protocol['profiles'][system], atoms, calculation == 'vc-relax'))
        result['stationarity'] = ref.stationary(result['prediction'], protocol['acceptance'])
        result['passed'] = True
    except Exception as exc:
        result.update(passed=False, error=repr(exc)); write(base/'completed.json', result); raise
    write(base/'completed.json', result)
    return result


def worker(system):
    import fcntl
    import resource
    import qe_distortion_grid as grid
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    protocol = read(OUT/'protocol.json'); destination = OUT/system
    with (destination/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            verify(protocol); receipt = read(GRID/'launch.json')['workers'][system]
            while grid.live_receipt(receipt):
                write(destination/'status.json', dict(phase='waiting_for_live_grid_worker', pid=os.getpid(),
                    dependency_pid=receipt['pid'], at_utc=now())); time.sleep(30)
            verify(protocol); predictions, gate = audit_grid(system)
            gate_path = destination/'grid_gate.json'
            if not gate_path.exists(): write(gate_path, gate)
            elif read(gate_path)['grid_completion_sha256'] != gate['grid_completion_sha256']:
                raise ValueError('Completed grid changed after start preparation')
            parent = read(GRID/'protocol.json')
            starts = plan_starts(parent['jobs'][system], predictions, protocol['rattle_seed'], protocol['rattle_sigma_A'])
            start_path = destination/'prepared_starts.json'
            if start_path.exists():
                if read(start_path) != starts: raise ValueError('Prepared starting structures changed')
            else: write(start_path, starts)
            outcomes = []
            for spec in starts:
                branch = spec['branch']; atoms = ref.from_record(spec['structure'])
                relaxed = run_case(system, branch+'/relax', atoms, protocol['levels'][system]['base'], 'vc-relax', protocol)
                fresh = run_case(system, branch+'/fresh_scf', ref.from_record(relaxed['structure']),
                    protocol['levels'][system]['base'], 'scf', protocol)
                outcomes.append(dict(fresh, branch=branch))
            selected = select_reference(outcomes); checks = {}
            for name in ['higher_cutoff', 'denser_kmesh']:
                probe = run_case(system, 'verification/'+name, ref.from_record(selected['structure']),
                    protocol['levels'][system][name], 'scf', protocol)
                checks[name] = dict(comparison=compare_convergence(selected['prediction'], probe['prediction'],
                    len(selected['structure']['numbers']), protocol['convergence_thresholds']),
                    stationarity=probe['stationarity'], magnetic_audit=probe['magnetic_audit'])
            write(destination/'reference_convergence.json', checks)
            if not all(v['comparison']['passed'] and v['stationarity']['passed'] and v['magnetic_audit']['passed'] for v in checks.values()):
                raise ValueError('Relaxed reference needs a separately recorded convergence or relaxation extension')
            final = dict(selected, scope=protocol['scope'], selected_at_utc=now(),
                grid_gate_sha256=sha(gate_path), prepared_starts_sha256=sha(start_path),
                reference_convergence_sha256=sha(destination/'reference_convergence.json'),
                case_receipts_sha256={str(p.relative_to(destination)):sha(p) for p in destination.glob('*/*/completed.json')})
            write(destination/'selected_reference.json', final)
            write(destination/'completed.json', dict(at_utc=now(), system=system, passed=True,
                protocol_sha256=sha(OUT/'protocol.json'), selected_reference_sha256=sha(destination/'selected_reference.json'),
                branch_count=2, relaxed_cases=2, fresh_SCF_cases=2, convergence_SCF_cases=2))
            write(destination/'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now()))
        except Exception as exc:
            write(destination/'status.json', dict(phase='needs_diagnosis', pid=os.getpid(), at_utc=now(), error=repr(exc))); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register', action='store_true')
    group.add_argument('--system', choices=['SrMnO3', 'LaMnO3', 'CsPbI3_black'])
    args = parser.parse_args()
    if args.register: register()
    else: worker(args.system)
