"""Independent coverage and identity audit; never treats missing results as success."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import hashlib,json
from pathlib import Path
import numpy as np
from ase.io import read
ROOT=Path(__file__).resolve().parents[2]
source=hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT/'src/atomlens').glob('*.py')))).hexdigest()
checks={}
for model in ['mace-mp','chgnet']:
    folder=ROOT/'results/validation'/model
    manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['source_sha256']==source
    paths=sorted((folder/'samples').glob('*.json'));assert len(paths)==120
    identities=set();maxres=0
    for p in paths:
        d=json.loads(p.read_text());meta=d['meta'];r=d['result']
        identity=(meta['angle'],meta['strain'],meta['seed'],meta['state']);assert identity not in identities
        identities.add(identity)
        atoms=read(p.with_suffix('.extxyz'));assert len(atoms)==meta['n_atoms']
        assert len(atoms)==(40 if meta['state']=='perfect' else 39)
        attr=np.array(r['attribution']);assert np.isfinite(attr).all()
        calculated=attr.sum()-(r['energy_full']-r['energy_closed'])
        assert abs(calculated-r['completeness_residual'])<1e-10
        maxres=max(maxres,r['relative_residual'])
    expected={(a,s,seed,state) for a in [0,4,8,12,16] for s in [-.02,0,.02]
              for seed in [None,17,29,43] for state in ['perfect','vacancy']}
    assert identities==expected
    sym=[r for p in folder.glob('symmetry_*.json') for r in json.loads(p.read_text())['rows']]
    assert len(sym)==12 and all(r['n_common']==r['n_base'] for r in sym)
    assert max(r['energy_error'] for r in sym)<(1e-8 if model=='mace-mp' else 1e-3)
    assert max(r['attribution_max_error'] for r in sym)<(1e-8 if model=='mace-mp' else 1e-3)
    assert len(list(folder.glob('convergence_*.json')))==2
    assert len(list(folder.glob('size_n*.json')))==5
    checks[model]=dict(matrix_coverage=True,sample_identity=True,residual_recomputed=True,
                       symmetry_full_alignment=True,max_relative_residual=maxres,
                       under_target=maxres<=1e-3,source_sha256=source)
channels=[json.loads(p.read_text())['channels'] for p in (ROOT/'results/validation/mace-mp/samples').glob('*.json') if 'channels' in json.loads(p.read_text())]
assert len(channels)==12
assert max(c['edge_sum_max_error'] for c in channels)<1e-10
for c in channels:
    assert all(sum(b['width'] for b in layer)==2048 for layer in c['layout'])
checks['channels']=dict(complete_width=2048,n_cases=12,sum_max_error=max(c['edge_sum_max_error'] for c in channels))
(ROOT/'report/independent_audit.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
