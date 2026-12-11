"""Check the deployed three-material route configuration without registering jobs.

This captures source/protocol compatibility and the actual reference-worker
gates. It does not infer completion from a path, status file, or launch receipt.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/matched_reference_routes_20261119.json'
OUTPUT = ROOT / 'results/qe_matched_reference_routes_20261119'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())


def process_identity(handle):
    proc = Path('/proc') / str(handle['pid'])
    try:
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        command = (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:
        return {'pid': handle['pid'], 'live': False, 'reason': 'handle missing'}
    ticks = int(fields[19])
    matched = command == handle['command'] and (
        'start_ticks' not in handle or ticks == handle['start_ticks'])
    return dict(pid=handle['pid'], live=matched and fields[0] not in ['Z', 'X'],
                state=fields[0], command=command, start_ticks=ticks,
                command_matches_receipt=command == handle['command'],
                receipt_has_start_ticks='start_ticks' in handle)


def main():
    import run_qe_matched_phonons_fftw_20261119 as executor
    if OUTPUT.exists():
        raise FileExistsError('Preserve the existing route audit; no overwrite')
    formal = [executor.OUT, ROOT / 'results/model_matched_phonons_fftw_20261119']
    if any(p.exists() for p in formal):
        raise ValueError('Formal state changed; inspect it before further preparation')
    raw = read(CONFIG)
    routes = executor.exact_routes(raw)
    if routes != raw:
        raise ValueError('Configuration must use normalized project-relative paths')
    checked = {}
    for system, route in routes.items():
        _, grid, reference, _ = executor.bind_route(route)
        folders = {stage: executor.inside(path) for stage, path in route.items()}
        protocols = {stage: read(path / 'protocol.json') for stage, path in folders.items()}
        grid.verify_registered(protocols['grid'])
        reference.verify(protocols['reference'])
        if any(system not in protocols[stage]['profiles'] for stage in folders):
            raise ValueError('Route does not contain its designated material')
        base = folders['reference']
        launch = read(base / 'launch.json')
        if launch['protocol_sha256'] != sha(base / 'protocol.json'):
            raise ValueError('Reference launch belongs to another protocol')
        handle = launch['workers'][system]
        before = process_identity(handle)
        if not before['live']:
            raise ValueError('Reference state changed; inspect its final evidence')
        try:
            executor.verify_reference(system, route)
        except ValueError as exc:
            if str(exc) != 'Actual reference worker is still running: ' + system:
                raise
            gate = str(exc)
        else:
            raise AssertionError('A live reference producer must not be accepted')
        after = process_identity(handle)
        if not after['live'] or after['start_ticks'] != before['start_ticks']:
            raise ValueError('Reference producer changed during the audit')
        checked[system] = dict(route=route,
            protocols_sha256={stage: sha(path / 'protocol.json') for stage, path in folders.items()},
            reference_launch_sha256=sha(base / 'launch.json'),
            protocol_and_source_compatibility=True, actual_reference_worker=after,
            reference_gate_rejection=gate,
            completed_reference_present=(base / system / 'completed.json').exists())
    if any(p.exists() for p in formal):
        raise AssertionError('Formal outputs appeared during a preparation-only audit')
    result = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        configuration=str(CONFIG.relative_to(ROOT)), configuration_sha256=sha(CONFIG),
        script_sha256=sha(__file__), executor_sha256=sha(executor.__file__),
        passed_configuration_checks=True, materials=checked, references_ready=False,
        formal_registration_created=False, SCFs_launched=0,
        capacity_status='Full large-supercell matrix still requires a verified resource/runtime solution.',
        scope='Deployed path and protocol compatibility plus current live-reference rejection only; no physical reference or phonon acceptance.')
    OUTPUT.mkdir()
    (OUTPUT / 'completed.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(passed_configuration_checks=True, materials=len(checked),
        live_reference_rejections=len(checked), SCFs_launched=0,
        receipt_sha256=sha(OUTPUT / 'completed.json'))))


if __name__ == '__main__':
    main()
