"""Freeze new validation evidence and actual process identities, without restarts."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

ROOT = Path('/GenSIvePFS/users/yzhding/srt')


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / ('results/validation_checkpoint_' + stamp)
    out.mkdir(exist_ok=False)
    payload = {}
    def capture(path):
        if path.is_file():
            payload[str(path.relative_to(ROOT))] = path.read_bytes()
    folders = ['results/npt_geometry414_extension_20261118', 'results/lamno3_cutoff_pair_audit_20261118',
               'results/qe_gpu_build_verified_20261118', '.physics-packages/qe_gpu_build_20261118_v2',
               'results/qe_gpu_parity_20261118_v2', 'results/qe_gpu_parity_audit_20261118',
               'results/qe_gpu_precision_20261118', 'results/qe_initializer_precision_20261118',
               'results/lamno3_chgnet_double_refinement_20261118', 'results/lamno3_chgnet_full_refinement_audit_20261118',
               'results/qe_distortion_convergence_continuation_20261117']
    processes = {}
    for relative in folders:
        base = ROOT / relative
        for name in ['protocol.json', 'launch.json', 'status.json', 'completed.json', 'failure.json', 'audit.json', 'archive_receipt.json']:
            capture(base / name)
        for launch in [base / 'launch.json']:
            if not launch.exists():
                continue
            receipt = json.loads(launch.read_text())
            if 'pid' not in receipt:
                continue
            proc = Path('/proc') / str(receipt['pid'])
            try:
                args = proc.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0')
                state = proc.joinpath('stat').read_text().split(') ', 1)[1].split()[0]
                processes[relative] = dict(pid=receipt['pid'], command=args, state=state,
                    launch_command_matches=args == receipt.get('command'), live=state != 'Z' and bool(args[0]))
            except FileNotFoundError:
                processes[relative] = dict(pid=receipt['pid'], live=False, reason='missing_handle')
    for name in ['audit_npt_geometry414_extension_20261118.py', 'audit_lamno3_cutoff_pair_20261118.py',
                 'audit_qe_gpu_build_20261118.py', 'audit_lamno3_full_refinement_20261118.py',
                 'diagnose_qe_gpu_precision_20261118.py', 'audit_qe_gpu_parity_20261118.py']:
        capture(ROOT / 'experimental/.original' / name)
    for base in [ROOT / 'results/qe_gpu_parity_20261118_v2', ROOT / 'results/qe_initializer_precision_20261118']:
        for receipt in base.rglob('completed.json'):
            if receipt.parent == base:
                continue
            capture(receipt)
            folder = receipt.parent
            for name in ['input.in', 'pw.out', 'process.json', 'scratch/reference.save/data-file-schema.xml']:
                capture(folder / name)
    audit = ROOT / 'results/lamno3_chgnet_full_refinement_audit_20261118'
    for path in audit.glob('LaMnO3__*.json'):
        capture(path)
    for system in ['SrMnO3', 'LaMnO3', 'CsPbI3_black']:
        capture(ROOT / 'results/qe_distortion_convergence_continuation_20261117' / system / 'status.json')
    for relative in folders[:3]:
        capture(ROOT / relative / 'audit_evidence.zip')
    summary = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        previous_goal_turn_classification='progress: rendered and delivered the 16-page report with verified evidence/source archives',
        current_goal_turn_classification='progress: extended statistical verification to 414 stages; independently audited new La cutoff outputs; verified successful GPU compilation; started stronger phonon numerical replay and GPU residual/initializer diagnostics',
        processes=processes,
        outstanding='Independent cutoff/kmesh and signed distortion paths, matched DFT phonons and relaxed structures, all registered MD size/time/seed/rate checks, and downstream physical comparisons are incomplete. The goal remains active.',
        report_policy='The delivered report retains its fixed 403-stage sampling population. New 414-stage evidence does not overwrite that snapshot.')
    payload[str((out / 'checkpoint.json').relative_to(ROOT))] = json.dumps(summary, indent=2).encode()
    (out / 'checkpoint.json').write_text(json.dumps(summary, indent=2))
    capture(Path(__file__))
    with zipfile.ZipFile(out / 'checkpoint.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr('manifest.json', json.dumps({name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}, indent=2))
    digest = hashlib.sha256((out / 'checkpoint.zip').read_bytes()).hexdigest()
    receipt = dict(path=str((out / 'checkpoint.zip').relative_to(ROOT)), sha256=digest, files=len(payload), processes=processes)
    (out / 'archive_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
