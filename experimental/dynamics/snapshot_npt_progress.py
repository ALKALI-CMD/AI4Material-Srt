"""Capture every completed original NPT group, requiring explicit focus groups."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import re
import snapshot_npt_comparisons_20261119 as original

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA = '0b0be8bdf0d5abf22c0d1835d82d22aa3e7bfe04bab2004f303ca76a5c893cf1'


def main(label, systems, models):
    assert re.fullmatch('[a-z0-9_]+', label)
    assert len(systems) == len(set(systems)) and len(models) == len(set(models))
    assert hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() == SOURCE_SHA
    assert original.ROOT == ROOT
    required = {f'velocity_replicates__{s}__{m}' for s in systems for m in models}
    coverage = json.loads((original.PANEL / 'coverage.json').read_text())
    assert required and required <= set(coverage['groups']), 'Every requested focus group must already be complete'
    out = ROOT / 'results' / ('npt_progress_snapshot_20261119_' + label)
    previous = original.OUT
    try:
        original.OUT = out
        original.main()
    finally:
        original.OUT = previous
    receipt = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_snapshot_source_sha256=SOURCE_SHA, required_groups=sorted(required),
        archive_sha256=hashlib.sha256(out.with_suffix('.zip').read_bytes()).hexdigest(),
        scientific_plan_groups=63, SCFs_launched=0, MD_launched=0,
        scope='All completed original comparison groups and all pending groups retained. Focus affects presentation only.')
    with (out / 'invocation.json').open('x') as f:
        json.dump(receipt, f, indent=2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--systems', nargs='+', required=True)
    ap.add_argument('--models', nargs='+', required=True)
    args = ap.parse_args()
    main(args.label, args.systems, args.models)
