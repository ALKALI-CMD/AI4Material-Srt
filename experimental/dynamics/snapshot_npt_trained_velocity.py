"""Capture the complete Sr/La seed-17 velocity groups and all finished controls.

The historical snapshot implementation is reused with an explicit new output
directory. Its source and its earlier archive remain unchanged.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA = '0b0be8bdf0d5abf22c0d1835d82d22aa3e7bfe04bab2004f303ca76a5c893cf1'
NAME = 'npt_trained_velocity_snapshot_20261119'
REQUIRED = {f'velocity_replicates__{system}__{model}'
            for system in ['SrMnO3', 'LaMnO3']
            for model in ['frozen_mace', 'frozen_chgnet', 'efs_seed17']}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import snapshot_npt_comparisons_20261119 as capture
    if sha(capture.__file__) != SOURCE_SHA or capture.ROOT != ROOT:
        raise ValueError('Historical snapshot source or project root changed')
    coverage = json.loads((capture.PANEL / 'coverage.json').read_text())
    missing = sorted(REQUIRED - set(coverage['groups']))
    if missing:
        raise ValueError('Full required groups are not yet available: ' + ', '.join(missing))
    capture.OUT = ROOT / 'results' / NAME
    capture.main()
    record = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        wrapper_sha256=sha(__file__), historical_source_sha256=SOURCE_SHA,
        explicit_output=str(capture.OUT.relative_to(ROOT)), required_complete_groups=sorted(REQUIRED),
        archive_sha256=sha(capture.OUT.with_suffix('.zip')),
        archive_receipt_sha256=sha(capture.OUT / 'archive_receipt.json'),
        SCFs_launched=0, MD_launched=0,
        scope='New snapshot destination; unchanged full 63-group plan and original acceptance flags.')
    with (capture.OUT / 'invocation.json').open('x') as f:
        json.dump(record, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
