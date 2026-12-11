"""Freeze every completed original group, requiring both Sr/La E/F/S seeds."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]
NAME='npt_two_materials_two_seeds_snapshot_20261119'
SOURCE_SHA='0b0be8bdf0d5abf22c0d1835d82d22aa3e7bfe04bab2004f303ca76a5c893cf1'
REQUIRED={f'velocity_replicates__{s}__{m}' for s in ['SrMnO3','LaMnO3']
          for m in ['frozen_mace','frozen_chgnet','efs_seed17','efs_seed29']}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import snapshot_npt_comparisons_20261119 as source
    assert sha(source.__file__)==SOURCE_SHA and source.ROOT==ROOT
    coverage=json.loads((source.PANEL/'coverage.json').read_text())
    assert REQUIRED<=set(coverage['groups']), 'Both materials and all four models must be complete'
    source.OUT=ROOT/'results'/NAME
    source.main()
    receipt=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),wrapper_sha256=sha(__file__),
                 historical_source_sha256=SOURCE_SHA,required_groups=sorted(REQUIRED),
                 archive_sha256=sha(source.OUT.with_suffix('.zip')),SCFs_launched=0,MD_launched=0,
                 scope='All complete original comparison groups, plus explicit pending coverage. Two fixed training seeds and two frozen models in each of Sr/La; three initial velocities each. No original group removed.')
    with (source.OUT/'invocation.json').open('x') as f:json.dump(receipt,f,indent=2)


if __name__=='__main__':main()
