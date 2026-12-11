"""Post hoc joint time/space diagnostic; preserve the original screening labels."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import zipfile
import audit_npt_sampling_extension_20261118 as temporal
import audit_npt_spatial440_20261118 as spatial

ROOT = temporal.ROOT
OUT = ROOT/'results/npt_joint440_diagnostic_20261118'
read, dump, sha, now = temporal.read, temporal.dump, temporal.sha, temporal.now


def main():
    assert not OUT.exists()
    old = temporal.previous_statistics()
    for path in (temporal.OUT/'statistics/cases').glob('*/audit.json'):
        row = read(path)
        assert row['case']['relative_folder'] not in old
        old[row['case']['relative_folder']] = row
    assert len(old) == 440
    assert sha(temporal.OUT/'audit_evidence.zip') == 'a1a268b501d0d6fb72f60fe174cf5f04fcf26f9a19546f6184ca4e41b5decd08'
    assert sha(spatial.OUT/'audit_evidence.zip') == '3e294d3365e6fb49ef04abd9dc3f318626c8dd033b39372bf1b1b09bd9e4501d'
    assert read(spatial.OUT/'completed.json')['passed_stages'] == 440
    files, rows = [Path(__file__), temporal.OUT/'completed.json', spatial.OUT/'completed.json'], []
    with zipfile.ZipFile(spatial.OUT/'audit_evidence.zip') as archive:
        manifest = json.loads(archive.read('manifest.json'))
        for path in sorted((spatial.OUT/'cases').glob('*/audit.json')):
            assert sha(path) == manifest[str(path.relative_to(ROOT))]
            s = read(path)
            case = s['case']
            t = old[case['relative_folder']]
            assert t['source_geometry_completion_sha256'] == case['geometry_completion_sha256']
            fields = {}
            for field, key in [('Q2', 'mean_Q2_A'), ('Q2_staggered_xy', 'mean_Q2_staggered_xy_A')]:
                stat = t['statistics'][key]
                spatial_result = s['spatial'][field]['recomputed']
                lengths = spatial_result.get('finite_q_lengths', [])
                ratios = [r['xi_OZ_A']/r['periodic_height_A'] for r in lengths if r['xi_OZ_A'] is not None]
                time_ok = bool(stat.get('adequate_effective_samples', False))
                if time_ok:
                    assert stat['effective_samples'] >= 20 and stat['complete_blocks'] >= 4
                fields[field] = dict(own_time_condition=time_ok, effective_samples=stat.get('effective_samples'),
                                     complete_blocks=stat.get('complete_blocks'), finite_length_axes=len(ratios),
                                     max_xi_over_periodic_height=max(ratios) if ratios else None,
                                     any_quarter_box_warning=any(r['reaches_quarter_box'] is True for r in lengths))
            rows.append(dict(case=case['relative_folder'], system=case['system'], temperature_K=case['stage']['temperature_K'],
                             direction=case['stage']['direction'], preliminary_passed=t['preliminary_passed'],
                             all_six_modes=t['all_six_mode_checks'],
                             temporal_RM_screen=t['preliminary_passed'] and t['all_six_mode_checks'], fields=fields))
    assert len(rows) == 440
    summary = {}
    for system in ['SrMnO3', 'LaMnO3', 'CsPbI3_black']:
        selected = [r for r in rows if r['system'] == system]
        rm = [r for r in selected if r['temporal_RM_screen']]
        fields = {}
        for field in ['Q2', 'Q2_staggered_xy']:
            own = [r for r in rm if r['fields'][field]['own_time_condition']]
            fields[field] = dict(with_own_time_condition=len(own),
                                 with_any_quarter_box_warning=sum(r['fields'][field]['any_quarter_box_warning'] for r in own),
                                 with_incomplete_finite_axes=sum(r['fields'][field]['finite_length_axes'] < 3 for r in own),
                                 by_temperature={str(temp):sum(r['temperature_K'] == temp for r in own)
                                                 for temp in sorted({r['temperature_K'] for r in own})})
        summary[system] = dict(stages=len(selected), preliminary_passed=sum(r['preliminary_passed'] for r in selected),
                               temporal_RM_screen=len(rm), fields=fields)
    OUT.mkdir()
    result = dict(at_utc=now(), stages=440, by_system=summary, rows=rows,
                  sources_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
                  parent_archives_sha256={str(p.relative_to(ROOT)):sha(p) for p in [temporal.OUT/'audit_evidence.zip', spatial.OUT/'audit_evidence.zip']},
                  scope='Post hoc diagnostic intersection of existing labels; not a new acceptance gate or independent samples. '
                        'First retain original preliminary checks plus all six R/M time conditions. Then require the '
                        'specific Q2 observable to satisfy its own existing effective-sample/block condition. '
                        'Finite-q xi is conditional on a Lorentzian assumption and the mean-cell convention; '
                        'a quarter-box flag is a reason to test size dependence, not proof of correlation length '
                        'divergence, stationarity, a phase transition, or an equilibrium critical point. '
                        'No old labels, thresholds, or trajectories are changed.')
    dump(OUT/'summary.json', result)
    files.append(OUT/'summary.json')
    with zipfile.ZipFile(OUT/'diagnostic_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in files:
            name = str(path.relative_to(ROOT));z.write(path,name);manifest[name] = sha(path)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(summary=summary,archive_sha256=sha(OUT/'diagnostic_evidence.zip'),files=len(manifest))))


if __name__ == '__main__':
    main()
