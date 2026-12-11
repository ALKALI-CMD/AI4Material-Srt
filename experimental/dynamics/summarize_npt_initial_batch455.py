"""Summarize the completed fixed NPT batch without changing any acceptance test."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import collections
import hashlib
import json
import zipfile
import audit_npt_initial_batch455_20261118 as audit

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
OUT = ROOT / 'results/npt_initial_batch455_summary_20261118'
SYSTEMS = ['SrMnO3', 'LaMnO3', 'CsPbI3_black']
MODES = [f'{mode}_{axis}_degrees' for mode in ['R', 'M'] for axis in range(3)]
sha, read, dump = audit.sha, audit.read, audit.dump


def summarize(rows):
    return dict(stages=len(rows), preliminary_passed=sum(r['preliminary_passed'] for r in rows),
        all_six_mode_checks=sum(r['all_six_mode_checks'] for r in rows),
        both_passed=sum(r['preliminary_passed'] and r['all_six_mode_checks'] for r in rows),
        all_geometry_valid=sum(r['fully_valid_production_frames']==r['production_frames'] for r in rows),
        production_frames=sum(r['production_frames'] for r in rows),
        fully_valid_production_frames=sum(r['fully_valid_production_frames'] for r in rows),
        failed_preliminary_checks=dict(collections.Counter(k for r in rows for k,v in r['checks'].items() if not v)))


def main():
    assert not OUT.exists()
    completed = read(audit.OUT / 'completed.json')
    receipt = read(audit.OUT / 'archive_receipt.json')
    assert sha(audit.OUT / 'audit_evidence.zip') == receipt['sha256']
    p = read(audit.OUT / 'protocol.json')
    audit.verify(p)
    assert completed['selected_stages'] == 455 and completed['all_selected_numerical_checks_passed']
    rows = audit.previous_statistics()
    for f in (audit.OUT / 'statistics/cases').glob('*/audit.json'):
        row = read(f)
        key = row['case']['relative_folder']
        assert key not in rows
        rows[key] = row
    cases = {c['relative_folder']:c for c in p['cases']}
    assert set(rows) == set(cases) and len(rows) == 455
    md = read(audit.MD / 'protocol.json')
    jobs = {j['key']:j for j in md['jobs']}
    compact = []
    for key, row in rows.items():
        case = cases[key]
        job = jobs[case['job']]
        assert row['case']['job'] == case['job'] and row['case']['stage'] == case['stage']
        assert row['source_manifest_sha256'] == case['source_manifest_sha256']
        assert row['preliminary_passed'] == all(row['checks'].values())
        assert set(row['mode_effective_sample_checks']) == set(MODES)
        expected_modes = {}
        for mode in MODES:
            st = row['statistics'][mode]
            expected_modes[mode] = bool(st['available'] and st['effective_samples'] >= 20 and st['complete_blocks'] >= 4)
        assert row['mode_effective_sample_checks'] == expected_modes
        assert row['all_six_mode_checks'] == all(expected_modes.values())
        compact.append(dict(relative_folder=key, system=job['system'], tier=job['tier'],
            model=job['name'], velocity_seed=job['velocity_seed'], repeat=job['repeat'],
            n_atoms=job['n_atoms'], stage=case['stage'],
            preliminary_passed=row['preliminary_passed'], all_six_mode_checks=row['all_six_mode_checks'],
            both_passed=row['preliminary_passed'] and row['all_six_mode_checks'],
            production_frames=row['production_frames'], fully_valid_production_frames=row['fully_valid_production_frames'],
            checks=row['checks'], statistics=row['statistics'],
            geometry_completion_sha256=row['source_geometry_completion_sha256'],
            MD_completion_sha256=case['source_completion_sha256']))
    for system in SYSTEMS:
        selected = [r for r in rows.values() if r['case']['system']==system]
        check = summarize(selected)
        original = completed['by_system'][system]
        assert check['stages'] == original['stages']
        assert check['preliminary_passed'] == original['preliminary_passed']
        assert check['all_six_mode_checks'] == original['all_six_mode_checks']
        assert check['both_passed'] == original['preliminary_and_all_modes']
    pilot = {}
    for system in SYSTEMS:
        selected = [r for r in compact if r['system']==system and r['tier']=='pilot']
        assert len(selected)==140 and len({r['model'] for r in selected})==20
        assert {r['velocity_seed'] for r in selected} == {37}
        assert all(r['repeat']==[2,2,2] and r['stage']['duration_ps']==5 for r in selected)
        pilot[system] = summarize(selected)
    dwell = [r for r in compact if r['tier']=='dwell_check']
    assert len(dwell)==35 and {r['system'] for r in dwell}=={'CsPbI3_black'}
    assert all(r['stage']['duration_ps']==10 for r in dwell)
    matched = [r for r in compact if r['tier']=='pilot' and r['system']=='CsPbI3_black'
               and r['model'] in {d['model'] for d in dwell}]
    assert len(matched)==35
    pairs = []
    for long in dwell:
        short = next(r for r in matched if r['model']==long['model'] and r['stage']['index']==long['stage']['index'])
        assert short['stage']['temperature_K']==long['stage']['temperature_K']
        assert short['velocity_seed']==long['velocity_seed'] and short['repeat']==long['repeat']
        pairs.append(dict(model=long['model'], stage_index=long['stage']['index'],
            temperature_K=long['stage']['temperature_K'], direction=long['stage']['direction'],
            short_relative_folder=short['relative_folder'], long_relative_folder=long['relative_folder'],
            short_valid_fraction=short['fully_valid_production_frames']/short['production_frames'],
            long_valid_fraction=long['fully_valid_production_frames']/long['production_frames']))
    summary = dict(at_utc=audit.now(), source_archive_sha256=receipt['sha256'],
        source_protocol_sha256=sha(audit.OUT/'protocol.json'), MD_protocol_sha256=sha(audit.MD/'protocol.json'),
        numerical_stages=455, pilot=pilot, Cs_matched_5ps=summarize(matched), Cs_10ps=summarize(dwell),
        model_order=[j['name'] for j in md['jobs'] if j['tier']=='pilot' and j['system']=='SrMnO3'],
        cases=compact, Cs_matched_validity_pairs=pairs,
        scope='Descriptive fixed-population comparison. Each material has 20 model entries x 7 linked temperature stages, one velocity seed, and 5 ps dwell. Temperature grids differ by material. CHGNet epoch-zero entries share weights and are not independent trained models. Neither stages nor frames are independent replicates. The 35 Cs 10 ps stages are separate, paired only by model, stage index, seed and size, not identical stochastic trajectories. Existing numerical and statistical decisions are retained; no spatial-size, equilibrium, DFT agreement or transition-temperature claim.')
    OUT.mkdir()
    dump(OUT/'summary.json',summary)
    files = [OUT/'summary.json',Path(__file__),audit.OUT/'protocol.json',audit.OUT/'completed.json',audit.OUT/'archive_receipt.json',audit.OUT/'audit_evidence.zip']
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for f in files:
            name = str(f.relative_to(ROOT));z.write(f,name);manifest[name]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt = dict(sha256=sha(OUT/'evidence.zip'),files=len(files),summary_sha256=sha(OUT/'summary.json'))
    dump(OUT/'receipt.json',receipt)
    print(json.dumps(dict(receipt=receipt,pilot=pilot,Cs_matched_5ps=summarize(matched),Cs_10ps=summarize(dwell))))


if __name__=='__main__':
    main()
