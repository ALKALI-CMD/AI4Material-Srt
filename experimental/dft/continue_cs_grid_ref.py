"""Explicit Cs continuation after the clean SCF restart passes all ten cases.

The original signed grid, two relaxation starts and six reference calculations
are retained. Sr/La remain on their original routes. No automatic registration,
SCF restart, phonon launch or relaxation of a physical acceptance criterion.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import io
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = 'CsPbI3_black'
DEPENDENCY = ROOT / 'results/qe_Cs_convergence_restart_20261119'
GRID = ROOT / 'results/qe_Cs_distortion_grid_continuation_20261119'
REFERENCE = ROOT / 'results/qe_Cs_relaxed_references_continuation_20261119'
PREFLIGHT = ROOT / 'results/qe_Cs_downstream_preflight_20261119'
OLD_GRID = ROOT / 'results/qe_distortion_grid_20261117'
OLD_REFERENCE = ROOT / 'results/qe_relaxed_references_20261117'
PARENT_SHA = 'c52f8188e70e53d14deea95843cc670408f834029d6c0276365386980165b27d'
EXTRA_SOURCES = [Path(__file__).name, 'test_cs_grid_reference_continuation_20261119.py']
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def actual(handle):
    p = Path('/proc') / str(handle['pid'])
    try:
        state = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        command = (p / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:
        return False
    if 'start_ticks' not in handle:
        raise ValueError('A process start identity is required')
    return state[0] != 'Z' and int(state[19]) == handle['start_ticks'] and command == handle['command']


def modules():
    import qe_distortion_grid as grid
    import qe_relaxed_references as reference
    import resume_cs_convergence_20261119 as recovery
    return grid, reference, recovery


def bind():
    grid, reference, recovery = modules()
    grid.DEPENDENCY, grid.OUT = DEPENDENCY, GRID
    reference.GRID, reference.OUT = GRID, REFERENCE
    return grid, reference, recovery


def verified_templates():
    grid, reference, _ = modules()
    grid.DEPENDENCY = ROOT / 'results/qe_distortion_convergence_continuation_20261117'
    grid.OUT = OLD_GRID
    reference.GRID, reference.OUT = OLD_GRID, OLD_REFERENCE
    gp, rp = read(OLD_GRID / 'protocol.json'), read(OLD_REFERENCE / 'protocol.json')
    grid.verify_registered(gp)
    reference.verify(rp)
    if set(gp['profiles']) != {'SrMnO3', 'LaMnO3', SYSTEM}:
        raise ValueError('Original three-material scope changed')
    bind()
    return gp, rp


def check_coverage(parent):
    expected = {level + '__' + sentinel for level in
                ['cut0_k2', 'cut1_k2', 'cut2_k2', 'cut2_k3', 'cut2_k4']
                for sentinel in ['cubic', 'coupled6']}
    jobs = parent['jobs']
    if set(jobs) != {SYSTEM} or len(jobs[SYSTEM]) != 10 or {j['key'] for j in jobs[SYSTEM]} != expected:
        raise ValueError('All ten original Cs convergence cases are required')


def parent_gate():
    grid, _, recovery = bind()
    if sha(DEPENDENCY / 'protocol.json') != PARENT_SHA:
        raise ValueError('Explicit recovery protocol changed')
    parent = read(DEPENDENCY / 'protocol.json')
    check_coverage(parent)
    recovery.verify_parent(parent)
    handles = [read(DEPENDENCY / 'launch.json'),
               read(DEPENDENCY / SYSTEM / recovery.KEY / 'process.json')]
    if any(actual(h) for h in handles):
        raise ValueError('Actual convergence worker or SCF is still live')
    if any(recovery.live(pid, start)['live'] for pid, start in recovery.OLD_HANDLES.items()):
        raise ValueError('An original Cs worker is live')
    completion = read(DEPENDENCY / 'completed.json')
    summary = DEPENDENCY / SYSTEM / 'completed.json'
    if (completion.get('cases') != 10 or not completion.get('numerically_converged')
            or completion.get('protocol_sha256') != PARENT_SHA
            or completion.get('material_summary_sha256') != sha(summary)):
        raise ValueError('Completed full convergence panel has not passed')
    # This re-decodes all ten original raw outputs, and independently repeats
    # both final cutoff and k-mesh E/F/S/relative-energy acceptance decisions.
    proof = grid.audit_dependency(SYSTEM, {})
    if not proof.get('passed') or len(proof['dependency_receipts_sha256']) != 10:
        raise ValueError('Independent replay lacks the full ten-case panel')
    return proof


def relocate_input(text, source, destination):
    old = str(source / 'scratch')
    matches = re.findall(r"(?m)^\s*outdir\s*=\s*'([^']+)'", text)
    if matches != [old] or text.count(old) != 1:
        raise ValueError('Ambiguous or foreign original scratch directory')
    changed = text.replace(old, str(destination / 'scratch'))
    physical = lambda s: [line for line in s.splitlines() if not re.match(r'\s*outdir\s*=', line)]
    if physical(changed) != physical(text):
        raise ValueError('Physical input changed')
    return changed


def prepared_protocols(gp0, rp0):
    from ase.io import read as ase_read
    import numpy as np
    grid, reference, _ = bind()
    parent = read(DEPENDENCY / 'protocol.json')
    if sha(DEPENDENCY / 'protocol.json') != PARENT_SHA:
        raise ValueError('Explicit recovery protocol changed')
    check_coverage(parent)
    gp, rp = copy.deepcopy(gp0), copy.deepcopy(rp0)
    gp['profiles'] = {SYSTEM: gp['profiles'][SYSTEM]}
    gp['jobs'] = {SYSTEM: gp['jobs'][SYSTEM]}
    gp['dependency_protocol_sha256'] = PARENT_SHA
    gp['registered_at_utc'] = rp['registered_at_utc'] = now()
    records, pending = [], []
    for job in gp['jobs'][SYSTEM]:
        source, target = OLD_GRID / SYSTEM / job['key'], GRID / SYSTEM / job['key']
        if sha(source / 'input.in') != job['input_sha256']:
            raise ValueError('Original registered grid input changed')
        text = relocate_input((source / 'input.in').read_text(), source, target)
        atoms = ase_read(io.StringIO(text), format='espresso-in')
        np.testing.assert_array_equal(atoms.numbers, job['structure']['numbers'])
        np.testing.assert_allclose(atoms.positions, job['structure']['positions_A'], rtol=0, atol=1e-9)
        np.testing.assert_allclose(atoms.cell.array, job['structure']['cell_A'], rtol=0, atol=1e-9)
        if len(atoms) != 40:
            raise ValueError('Original forty-atom geometry required')
        job['input_data']['control']['outdir'] = str(target / 'scratch')
        job['input_sha256'] = hashlib.sha256(text.encode()).hexdigest()
        if 'reuse_convergence_key' in job:
            original = (DEPENDENCY / SYSTEM / job['reuse_convergence_key'] / 'input.in').read_text()
            if grid.physical_lines(original) != grid.physical_lines(text):
                raise ValueError('Reusable convergence input differs physically')
        pending.append((target, text))
        records.append(dict(key=job['key'], input_sha256=job['input_sha256'], atoms=len(atoms),
                            only_outdir_changed=True, geometry_roundtrip=True))
    continuation = dict(material=SYSTEM, original_grid=str(OLD_GRID.relative_to(ROOT)),
        original_reference=str(OLD_REFERENCE.relative_to(ROOT)),
        original_grid_protocol_sha256=sha(OLD_GRID / 'protocol.json'),
        original_reference_protocol_sha256=sha(OLD_REFERENCE / 'protocol.json'),
        convergence_route=str(DEPENDENCY.relative_to(ROOT)),
        unchanged_other_material_routes={s: dict(grid=str(OLD_GRID.relative_to(ROOT)),
            reference=str(OLD_REFERENCE.relative_to(ROOT))) for s in ['SrMnO3', 'LaMnO3']},
        scope='Cs recovery only; all 17 signed-grid geometries, 20 mode points and six reference calculations retained. Sr and La remain on original routes. No phonon registration or execution.')
    gp['continuation'] = rp['continuation'] = continuation
    for p in [gp, rp]:
        p['scripts_sha256'].update({name: sha(ROOT / 'experimental/.original' / name) for name in EXTRA_SOURCES})
    for path in [OLD_GRID / 'protocol.json', OLD_REFERENCE / 'protocol.json']:
        gp['source_sha256'][str(path.relative_to(ROOT))] = sha(path)
    rp['profiles'] = {SYSTEM: rp['profiles'][SYSTEM]}
    rp['levels'] = {SYSTEM: rp['levels'][SYSTEM]}
    # Set to the exact serialized grid hash only after registration writes it.
    rp['grid_protocol_sha256'] = None
    rounds = []
    metadata = read(grid.core.PSEUDO / f"SSSP_1.3.0_{gp['profiles'][SYSTEM]['functional']}_efficiency.json")
    for job in gp['jobs'][SYSTEM]:
        atoms = reference.ref.from_record(dict(job['structure'],
            initial_magnetic_moments_muB=job['initial_magnetic_moments_muB']))
        for stage in ['vc-relax', 'scf']:
            text, identity, data = reference.ref.make_input(atoms, rp['profiles'][SYSTEM],
                rp['levels'][SYSTEM]['base'], REFERENCE / SYSTEM / 'preflight', metadata, grid.core.PSEUDO, stage)
            rounds.append(dict(key=job['key'], stage=stage, input_sha256=hashlib.sha256(text.encode()).hexdigest(), identity=identity, passed=True))
    assert_contract(gp, rp, gp0, rp0)
    return gp, rp, pending, dict(grid_inputs=records, reference_roundtrips=rounds)


def assert_contract(gp, rp, oldg, oldr):
    for k in ['profiles', 'jobs']:
        if set(gp[k]) != {SYSTEM}: raise ValueError('Continuation must cover exactly the Cs route')
    jobs = gp['jobs'][SYSTEM]
    if len(jobs) != 17 or sum(len(j['aliases']) for j in jobs) != 20:
        raise ValueError('Full signed grid is mandatory')
    for new, old in zip(jobs, oldg['jobs'][SYSTEM], strict=True):
        a, b = copy.deepcopy(new), copy.deepcopy(old)
        for row in [a, b]:
            row.pop('input_sha256'); row['input_data']['control'].pop('outdir')
        if a != b: raise ValueError('Original grid geometry, alias or physical settings changed')
    allowedg = {'registered_at_utc', 'profiles', 'jobs', 'dependency_protocol_sha256', 'scripts_sha256', 'source_sha256', 'continuation'}
    allowedr = {'registered_at_utc', 'profiles', 'levels', 'grid_protocol_sha256', 'scripts_sha256', 'continuation'}
    if {k:v for k,v in gp.items() if k not in allowedg} != {k:v for k,v in oldg.items() if k not in allowedg}:
        raise ValueError('Original grid scientific contract changed')
    if {k:v for k,v in rp.items() if k not in allowedr} != {k:v for k,v in oldr.items() if k not in allowedr}:
        raise ValueError('Original reference scientific contract changed')
    if (gp['profiles'][SYSTEM] != oldg['profiles'][SYSTEM]
            or rp['profiles'] != {SYSTEM: oldr['profiles'][SYSTEM]}
            or rp['levels'] != {SYSTEM: oldr['levels'][SYSTEM]}):
        raise ValueError('Original reference profiles or convergence probes changed')
    for current, original in [(gp, oldg), (rp, oldr)]:
        expected = dict(original['scripts_sha256'])
        expected.update({name:sha(ROOT/'experimental/.original'/name) for name in EXTRA_SOURCES})
        if current['scripts_sha256'] != expected:
            raise ValueError('Continuation source coverage changed')
    expected = dict(oldg['source_sha256'])
    expected.update({str(p.relative_to(ROOT)):sha(p) for p in
                    [OLD_GRID/'protocol.json', OLD_REFERENCE/'protocol.json']})
    if gp['source_sha256'] != expected:
        raise ValueError('Original protocol provenance changed')


def verify_registered():
    oldg, oldr = verified_templates()
    grid, reference, _ = bind()
    gp, rp = read(GRID / 'protocol.json'), read(REFERENCE / 'protocol.json')
    assert_contract(gp, rp, oldg, oldr)
    grid.verify_registered(gp)
    reference.verify(rp)
    return gp, rp


def register():
    if GRID.exists() or REFERENCE.exists():
        raise FileExistsError('Continuation directory already exists; preserve it')
    proof = parent_gate()  # No output directories before the full physical gate.
    oldg, oldr = verified_templates()
    gp, rp, pending, inputs = prepared_protocols(oldg, oldr)
    pre = read(PREFLIGHT / 'completed.json')
    if (not pre['passed'] or pre['SCFs_launched'] != 0 or pre['grid_inputs'] != 17
            or pre['reference_roundtrips'] != 34
            or set(pre['sources_sha256']) != set(EXTRA_SOURCES)
            or sha(PREFLIGHT/'input_audit.json') != pre['input_audit_sha256']
            or any(sha(ROOT / 'experimental/.original' / n) != h for n,h in pre['sources_sha256'].items())):
        raise ValueError('Complete unchanged input preparation evidence required')
    for name, digest in pre['original_protocols_sha256'].items():
        if sha(ROOT/name) != digest: raise ValueError('Preflight protocol dependency changed')
    GRID.mkdir()
    for folder, text in pending:
        folder.mkdir(parents=True); (folder / 'scratch').mkdir()
        (folder / 'input.in').write_text(text)
    dump(GRID / 'protocol.json', gp)
    dump(GRID / 'registration_convergence_gate.json', proof)
    rp['grid_protocol_sha256'] = sha(GRID / 'protocol.json')
    REFERENCE.mkdir(); (REFERENCE / SYSTEM).mkdir()
    dump(REFERENCE / 'protocol.json', rp)
    dump(REFERENCE / 'input_roundtrip_audit.json', inputs)
    verify_registered()
    return dict(registered=True, grid_geometries=17, mode_points=20, reused_sentinels=2,
                new_grid_SCFs=15, reference_calculations=6, phonons_launched=0)


def flat_launch_bridge(original_load):
    """Adapt only the recovery launch receipt, in this worker process.

    No file, physical protocol, decoded result or live foreign worker is edited.
    The frozen grid worker requires a material-indexed launch receipt.
    """
    def load(path):
        value = original_load(path)
        if Path(path) == DEPENDENCY / 'launch.json':
            if not all(k in value for k in ['pid', 'command', 'start_ticks']):
                raise ValueError('Expected the actual flat recovery process receipt')
            return {SYSTEM: value}
        return value
    return load


def worker(stage):
    parent_gate(); verify_registered()
    grid, reference, _ = bind()
    original_load, original_live = grid.core.load, grid.live_receipt
    try:
        grid.core.load = flat_launch_bridge(original_load)
        grid.live_receipt = actual
        if stage == 'grid': grid.worker(SYSTEM)
        elif stage == 'reference': reference.worker(SYSTEM)
        else: raise ValueError('Unknown stage')
    finally:
        grid.core.load, grid.live_receipt = original_load, original_live


def launch():
    parent_gate(); verify_registered()
    for folder in [GRID, REFERENCE]:
        if (folder / 'launch.json').exists() or (folder / 'worker.log').exists():
            raise FileExistsError('Worker already launched; inspect its actual process')
    receipts = {}
    for stage, folder in [('grid', GRID), ('reference', REFERENCE)]:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', TMPDIR=str(folder/'tmp'), XDG_CACHE_HOME=str(folder/'cache'))
        for name in ['tmp', 'cache']: (folder/name).mkdir(exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', stage]
        with (folder / 'worker.log').open('xb') as log:
            p = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        state = Path(f'/proc/{p.pid}/stat').read_text().rsplit(')',1)[1].split()
        handle = dict(pid=p.pid, start_ticks=int(state[19]), command=command, at_utc=now())
        dump(folder / 'launch.json', dict(workers={SYSTEM: handle}, protocol_sha256=sha(folder/'protocol.json')))
        receipts[stage] = handle
    return receipts


def preflight():
    if PREFLIGHT.exists(): raise FileExistsError('Preflight already recorded')
    oldg, oldr = verified_templates()
    gp, rp, pending, records = prepared_protocols(oldg, oldr)
    # Input generation is independent of the unfinished physical calculation.
    try:
        parent_gate(); gate = dict(accepted=True)
    except (ValueError, FileNotFoundError) as error:
        gate = dict(accepted=False, reason=str(error))
    if GRID.exists() or REFERENCE.exists(): raise ValueError('Input-only preparation created an execution directory')
    PREFLIGHT.mkdir()
    dump(PREFLIGHT / 'input_audit.json', records)
    result = dict(at_utc=now(), passed=True, SCFs_launched=0, grid_inputs=len(pending),
        reference_roundtrips=len(records['reference_roundtrips']), current_physical_gate=gate,
        input_audit_sha256=sha(PREFLIGHT/'input_audit.json'),
        sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in EXTRA_SOURCES},
        original_protocols_sha256={str(p.relative_to(ROOT)):sha(p) for p in
            [OLD_GRID/'protocol.json', OLD_REFERENCE/'protocol.json', DEPENDENCY/'protocol.json']},
        scope='Input preparation only. Registration must independently accept all ten completed convergence cases first. No automatic downstream or phonon launch.')
    dump(PREFLIGHT/'completed.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--register', action='store_true')
    group.add_argument('--launch', action='store_true')
    group.add_argument('--worker', choices=['grid', 'reference'])
    args = parser.parse_args()
    if args.preflight: value = preflight()
    elif args.register: value = register()
    elif args.launch: value = launch()
    else: value = worker(args.worker)
    print(json.dumps(value, allow_nan=False), flush=True)
