"""Versioned recovery of the unchanged model panel after I/O preflight failures.

Only the output directory and DFT-dispatch dependency change. Original source,
protocol, logs and stopped worker remain preserved. No model spectra existed.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
from pathlib import Path
import evaluate_matched_model_phonons as base

ROOT=Path(__file__).resolve().parents[2]
ORIGINAL=ROOT/'results/model_matched_phonons_20261117'
base.OUT=ROOT/'results/model_matched_phonons_recovery_20261117'
base.DISPATCH=ROOT/'results/qe_matched_phonon_dispatch_v3_20261117'
base.SOURCES=base.SOURCES+['recover_matched_model_phonons.py','test_matched_phonon_recovery.py']


def assert_original_not_running_or_computed(original=ORIGINAL):
    receipt=base.dft.read(original/'launch.json')
    if base.process_state(receipt)['live']:raise RuntimeError('Original model worker is still live')
    if any(original.glob('*/forces_completed.json')) or any(original.glob('*/*/progress.json')) or (original/'completed.json').exists():
        raise ValueError('Existing physical model computations require explicit migration, not empty-panel recovery')
    if base.dft.read(original/'status.json')['phase']!='needs_diagnosis':
        raise ValueError('Original stopped dependency failure not established')


def verify_recovery():
    row=base.dft.read(base.OUT/'recovery.json')
    if row['original_protocol_sha256']!=base.dft.sha(ORIGINAL/'protocol.json'):
        raise ValueError('Original model protocol changed')
    if row['recovery_protocol_sha256']!=base.dft.sha(base.OUT/'protocol.json'):
        raise ValueError('Recovery model protocol changed')
    assert_original_not_running_or_computed()
    old=base.dft.read(ORIGINAL/'protocol.json');new=base.dft.read(base.OUT/'protocol.json')
    changed={'at_utc','source_sha256','DFT_dispatch_dependency'}
    if {k:v for k,v in old.items() if k not in changed}!={k:v for k,v in new.items() if k not in changed}:
        raise ValueError('Recovery changes models, geometry, numerical gates, GPU policy or experiment scope')


def register():
    assert_original_not_running_or_computed();base.register()
    base.dft.dump(base.OUT/'recovery.json',dict(at_utc=base.dft.now(),
        original_protocol_sha256=base.dft.sha(ORIGINAL/'protocol.json'),
        recovery_protocol_sha256=base.dft.sha(base.OUT/'protocol.json'),
        original_status_sha256=base.dft.sha(ORIGINAL/'status.json'),
        reason='Original model worker exited while waiting for failed two-thread I/O preflight. New dependency is the single-thread triple-control dispatch; all 648 calculations and acceptance gates are unchanged.',
        original_physical_cases=0))
    verify_recovery()


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.register:register()
    else:verify_recovery();base.run()
