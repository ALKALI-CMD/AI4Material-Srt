"""Archive the completed 42-structure by 16-weight attribution panel unchanged."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
BASE = ROOT / 'results/attribution_external_panel_20261117'
OUT = ROOT / 'results/attribution_raw_delivery_20261119'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())


def main():
    assert not OUT.exists()
    end = read(BASE / 'completed.json')
    p = read(BASE / 'protocol.json')
    assert end['cases'] == 672 and len(p['runs']) == 16 and len(p['panel']) == 42
    assert sha(BASE / 'protocol.json') == end['protocol_sha256']
    assert sha(BASE / 'summary.json') == end['summary_sha256']
    runs = {r['variant'] + (f"_seed{r['seed']}" if r.get('seed') is not None else ''): r for r in p['runs']}
    samples = {s['index']: s for s in p['panel']}
    expected = {f'{name}_sample{i:02d}.json' for name in runs for i in samples}
    assert set(end['results_sha256']) == expected
    assert {f.name for f in (BASE / 'cases').glob('*.json')} == expected
    files = [BASE / n for n in ['protocol.json', 'completed.json', 'summary.json', 'launch.json']]
    files += [ROOT / 'experimental/.original' / n for n in ['external_attribution_panel.py', 'evaluate_bounded_attribution.py']]
    files.append(Path(__file__).resolve())
    for name, digest in end['results_sha256'].items():
        f = BASE / 'cases' / name
        assert sha(f) == digest, name
        row = read(f)
        assert row['protocol_sha256'] == end['protocol_sha256']
        assert row['run'] == runs[row['model_name']]
        sample = samples[row['sample']]
        assert row['source_id'] == sample['source_id'] and row['stratum'] == sample['stratum']
        assert row['formula'] == sample['formula'] and row['n_atoms'] == sample['n_atoms']
        assert len(row['keys']) == len(row['distances_A']) == len(row['attribution']) == row['interventions']['n_pairs']
        files.append(f)
    OUT.mkdir()
    with zipfile.ZipFile(OUT / 'evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for f in files:
            data = f.read_bytes()
            n = f.relative_to(ROOT).as_posix()
            manifest[n] = hashlib.sha256(data).hexdigest()
            if f.parent == BASE / 'cases':
                assert manifest[n] == end['results_sha256'][f.name]
            z.writestr(n, data)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    receipt = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   sha256=sha(OUT / 'evidence.zip'), files=len(manifest) + 1,
                   bytes=(OUT / 'evidence.zip').stat().st_size,
                   cases=672, source_structures=42, weights=16,
                   protocol_sha256=end['protocol_sha256'], completion_sha256=sha(BASE / 'completed.json'),
                   scope='All original case records without filtering. This archive contains no new predictions, training, independent samples or physical validation. Original raw result hashes remain unchanged.')
    (OUT / 'archive_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
