"""Independent spatial-correlation audit for the frozen 440-stage population.

Use real sine/cosine transforms, site covariance matrices, and a certified
integer-image distance search instead of the original complex einsum/ASE MIC.
The geometry fields remain inputs; this does not independently assign bonds.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import itertools
import json
import os
import subprocess
import sys
import zipfile
import numpy as np

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
MD = ROOT / 'results/npt_heating_cooling_20261117'
OBS = ROOT / 'results/npt_observables_20261117'
PARENT = ROOT / 'results/npt_sampling_extension_20261118_0911'
OUT = ROOT / 'results/npt_spatial440_audit_20261118'
ATOL, RTOL = 1e-9, 1e-9
GROUPS = {'R_rotation': (0, 3), 'M_rotation': (3, 6), 'Q2': (6, 7), 'Q2_staggered_xy': (7, 8)}
read = lambda p: json.loads(p.read_text())
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def image_distances(fractional_difference, cell):
    """Exhaustive integer translations with a singular-value exclusion bound."""
    reduced = fractional_difference - np.rint(fractional_difference)
    smallest = float(np.linalg.svd(cell, compute_uv=False)[-1])
    assert smallest > 0
    for radius in range(1, 8):
        shifts = np.array(list(itertools.product(range(-radius, radius+1), repeat=3)))
        candidates = (reduced[:, None, :] - shifts[None, :, :]) @ cell
        distances = np.sqrt(np.min(np.sum(candidates*candidates, axis=2), axis=1))
        # Any omitted integer image has at least one fractional coordinate
        # farther than radius+0.5; its Cartesian norm exceeds this bound.
        bound = smallest * (radius+.5)
        if np.max(distances) < bound - 1e-12:
            return distances, dict(image_radius=radius, excluded_image_lower_bound_A=bound,
                                   maximum_selected_distance_A=float(np.max(distances)))
    raise ValueError('Could not certify the minimum-image search')


def reference(fields, fractional_sites, cell):
    field = np.asarray(fields, dtype=np.float64)
    frames, sites, components = field.shape
    if frames < 8:
        return dict(available=False, reason='Fewer than eight fully valid geometry frames'), {}
    assert np.isfinite(field).all()
    centered = field - field.mean(axis=0, keepdims=True)
    covariance = np.zeros((sites, sites))
    for component in range(components):
        sample = centered[:, :, component]
        covariance += sample.T @ sample / frames
    powers, closure = [], []
    for q in np.vstack([np.zeros(3), np.eye(3)]):
        angles = 2*np.pi*(fractional_sites @ q)
        cosine, sine = np.cos(angles), np.sin(angles)
        power = 0.
        for component in range(components):
            sample = centered[:, :, component]
            real, imag = sample @ cosine, sample @ sine
            power += np.dot(real, real) + np.dot(imag, imag)
        power /= frames * sites
        quadratic = float((cosine @ covariance @ cosine + sine @ covariance @ sine) / sites)
        np.testing.assert_allclose(power, quadratic, rtol=RTOL, atol=ATOL)
        closure.append(abs(float(power)-quadratic))
        powers.append(float(power))
    volume = abs(float(np.linalg.det(cell)))
    qnorm = np.array([2*np.pi*np.linalg.norm(np.cross(cell[(a+1)%3], cell[(a+2)%3])) / volume
                      for a in range(3)])
    lengths = []
    for axis, norm in enumerate(qnorm):
        s0, sq = powers[0], powers[axis+1]
        ratio = s0 / sq if sq > 1e-20 else None
        xi = float(np.sqrt(ratio-1)/norm) if ratio is not None and ratio >= 1 else None
        period = float(2*np.pi/norm)
        lengths.append(dict(axis=axis, q_magnitude_per_A=float(norm), S0_over_Sq=ratio,
                            xi_OZ_A=xi, periodic_height_A=period,
                            reaches_quarter_box=None if xi is None else xi >= period/4))
    ii, jj = np.triu_indices(sites, k=1)
    distances, proof = image_distances(fractional_sites[jj]-fractional_sites[ii], cell)
    width = (volume/sites)**(1/3)/2
    edges = np.arange(0, np.min(2*np.pi/qnorm)/2 + width*.50001, width)
    self_variance = float(np.trace(covariance)/sites)
    bins = []
    for left, right in zip(edges[:-1], edges[1:]):
        choose = (distances > left) & (distances <= right)
        if choose.any():
            value = float(np.mean(covariance[ii[choose], jj[choose]]))
            bins.append(dict(mean_distance_A=float(np.mean(distances[choose])), pairs=int(choose.sum()),
                             connected_covariance=value,
                             normalized_correlation=value/self_variance if self_variance > 1e-20 else None))
    return dict(available=True, frames=frames, sites=sites, components=components,
                connected_structure_factors=powers, finite_q_lengths=lengths,
                connected_pair_correlation=bins), dict(**proof,
                covariance_power_max_error=max(closure), self_covariance=self_variance)


def differences(actual, expected, path=''):
    """Collect discrepancies without converting an unavailable result to zero."""
    result = []
    if isinstance(actual, dict):
        for key, value in actual.items():
            if key not in expected:
                result.append(dict(path=path+'/'+key, reason='missing_key'))
            else:
                result += differences(value, expected[key], path+'/'+key)
    elif isinstance(actual, list):
        if not isinstance(expected, list) or len(actual) != len(expected):
            result.append(dict(path=path, reason='length', actual_length=len(actual), expected=expected))
        else:
            for i, value in enumerate(actual):
                result += differences(value, expected[i], path+'/'+str(i))
    elif actual is None or isinstance(actual, (bool, str, int)):
        if actual != expected:
            result.append(dict(path=path, actual=actual, expected=expected))
    elif expected is None or not np.isclose(actual, expected, rtol=RTOL, atol=ATOL):
        result.append(dict(path=path, actual=actual, expected=expected))
    return result


def component_test():
    import analyze_npt_heating_cooling as production
    rng = np.random.default_rng(440031)
    cases = []
    for n in [2, 3, 4]:
        sites = np.array(list(itertools.product(range(n), repeat=3)), dtype=float)/n
        for skew in [False, True]:
            cell = np.array([[4.*n, 0, 0], [.37*n, 4.2*n, 0], [.23*n, -.41*n, 3.8*n]]) if skew else np.eye(3)*4*n
            for components in [1, 3]:
                for kind in ['random', 'constant', 'uniform_time', 'short']:
                    frames = 7 if kind == 'short' else 43
                    fields = rng.normal(size=(frames, len(sites), components))
                    if kind == 'constant':
                        fields[:] = 2.
                    elif kind == 'uniform_time':
                        fields[:] = np.sin(np.arange(frames)*.3)[:, None, None]
                    actual, proof = reference(fields, sites, cell)
                    expected = production.spatial_diagnostics(fields, sites, cell)
                    delta = differences(actual, expected)
                    cases.append(dict(n=n, skew=skew, components=components, kind=kind,
                                      passed=not delta, discrepancies=delta, proof=proof))
    target = ROOT / 'results/npt_spatial_component_tests_20261118'
    target.mkdir(exist_ok=True)
    name = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json'
    result = dict(at_utc=now(), source_sha256=sha(Path(__file__)),
                  production_source_sha256=sha(Path(production.__file__)),
                  tests=len(cases), passed=sum(c['passed'] for c in cases), cases=cases,
                  tolerances=dict(atol=ATOL, rtol=RTOL))
    dump(target/name, result)
    print(json.dumps(dict(path=str(target/name), tests=len(cases), passed=result['passed'],
                         failures=[c for c in cases if not c['passed']][:3])))
    assert result['passed'] == result['tests']


def register():
    assert not OUT.exists()
    tests = [p for p in (ROOT / 'results/npt_spatial_component_tests_20261118').glob('*.json')
             if read(p)['source_sha256'] == sha(Path(__file__)) and read(p)['passed'] == read(p)['tests'] == 48]
    assert tests
    test = sorted(tests)[-1]
    parent = read(PARENT / 'completed.json')
    assert parent['selected_stages'] == 440 and parent['all_selected_numerical_checks_passed']
    cases = read(PARENT / 'protocol.json')['cases']
    assert len(cases) == 440
    selected = []
    for case in cases:
        folder = OBS / case['relative_folder']
        completed = read(folder / 'completed.json')
        assert completed['source_completion_sha256'] == case['source_completion_sha256']
        assert completed['source_manifest_sha256'] == case['source_manifest_sha256']
        for name, digest in completed['artifact_sha256'].items():
            assert sha(folder/name) == digest
        selected.append(dict(case, geometry_completion_sha256=sha(folder/'completed.json')))
    deps = [PARENT/'protocol.json', PARENT/'completed.json', MD/'protocol.json', OBS/'protocol.json', test]
    OUT.mkdir()
    (OUT/'cases').mkdir()
    p = dict(at_utc=now(), cases=selected, source_sha256=sha(Path(__file__)),
             dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in deps},
             component_tests=str(test.relative_to(ROOT)), tolerances=dict(atol=ATOL, rtol=RTOL),
             scope='Recompute four spatial observables for each of the fixed 440 stages. '
                   'Independent real transforms, covariance-matrix closure, certified integer-image '
                   'distances and reciprocal cross-products. Verify geometry/source hashes and '
                   'reconstruct the production mean cell from raw trajectory chunks. Existing '
                   'geometry fields and validity masks are inputs, not independently reconstructed '
                   'chemical bonds. No inferred equilibrium, fitted thermodynamic length or Tc. '
                   'Discrepancies are retained; no original outputs or criteria are changed.')
    dump(OUT/'protocol.json', p)
    print(json.dumps(dict(registered=True, stages=440, observables=1760, protocol_sha256=sha(OUT/'protocol.json'))))


def verify(p):
    assert sha(Path(__file__)) == p['source_sha256']
    for name, digest in p['dependencies_sha256'].items():
        assert sha(ROOT/name) == digest


def run():
    p = read(OUT/'protocol.json')
    verify(p)
    jobs = {j['key']:j for j in read(MD/'protocol.json')['jobs']}
    rows, archive_files = [], [OUT/'protocol.json', OUT/'launch.json', Path(__file__)]
    archive_files += [ROOT/name for name in p['dependencies_sha256']]
    for index, case in enumerate(p['cases']):
        dump(OUT/'status.json', dict(phase='spatial_audit', pid=os.getpid(), at_utc=now(), done=index, total=440,
                                     case=case['relative_folder']))
        folder = OBS/case['relative_folder']
        source = MD/case['relative_folder']
        assert sha(folder/'completed.json') == case['geometry_completion_sha256']
        assert sha(source/'completed.json') == case['source_completion_sha256']
        assert sha(source/'manifest.json') == case['source_manifest_sha256']
        original = read(folder/'completed.json')
        for name, digest in original['artifact_sha256'].items():
            assert sha(folder/name) == digest
        with np.load(folder/'geometry_arrays.npz', allow_pickle=False) as z:
            times, valid = z['time_ps'].copy(), z['fully_valid'].copy()
            fields = z['site_fields'].copy()
        raw_times, raw_cells = [], []
        manifest = read(source/'manifest.json')
        for chunk in manifest['chunks']:
            path = source/chunk['file']
            assert sha(path) == chunk['sha256']
            with np.load(path, allow_pickle=False) as z:
                raw_times.extend(z['time_ps'].tolist())
                raw_cells.extend(z['cell_A'].copy())
        np.testing.assert_array_equal(times, raw_times)
        production = times > case['stage']['equilibration_ps']
        assert int(production.sum()) == original['production_frames']
        usable = production & valid
        assert int(usable.sum()) == original['fully_valid_production_frames']
        cell = np.asarray(raw_cells)[production].mean(axis=0)
        reference_grid = jobs[case['job']]['geometry_reference']
        carts = np.array(reference_grid['b_site_indices']) @ np.array(reference_grid['b_basis_A'])
        frac = np.linalg.solve(np.array(reference_grid['cell_A']).T, carts.T).T
        selected = fields[usable]
        checks = {}
        for name, (first, last) in GROUPS.items():
            recomputed, proof = reference(selected[:, :, first:last], frac, cell)
            delta = differences(recomputed, original['spatial'][name])
            checks[name] = dict(passed=not delta, discrepancies=delta, recomputed=recomputed, proof=proof)
        target = OUT/'cases'/f'{index:03d}'
        target.mkdir()
        np.savez_compressed(target/'inputs.npz', fields=selected, fractional_sites=frac, mean_cell_A=cell,
                            production_mask=production, valid_mask=valid, time_ps=times)
        row = dict(case=case, passed=all(c['passed'] for c in checks.values()), spatial=checks,
                   raw_chunks_verified=len(manifest['chunks']), production_frames=int(production.sum()),
                   fully_valid_production_frames=int(usable.sum()), inputs_sha256=sha(target/'inputs.npz'))
        dump(target/'audit.json', row)
        rows.append(row)
        archive_files += [target/'audit.json', target/'inputs.npz', folder/'completed.json']
    verify(p)
    by_system = {}
    for system in sorted({r['case']['system'] for r in rows}):
        selected = [r for r in rows if r['case']['system'] == system]
        groups = {}
        for name in GROUPS:
            values = [r['spatial'][name]['recomputed'] for r in selected]
            lengths = [v for value in values if value['available'] for v in value['finite_q_lengths']]
            groups[name] = dict(stages_available=sum(v['available'] for v in values),
                                available_axes=sum(v['xi_OZ_A'] is not None for v in lengths),
                                quarter_box_axes=sum(v['reaches_quarter_box'] is True for v in lengths),
                                unavailable_axes=sum(v['xi_OZ_A'] is None for v in lengths))
        by_system[system] = dict(stages=len(selected), passed=sum(r['passed'] for r in selected), observables=groups)
    result = dict(at_utc=now(), selected_stages=len(rows), passed_stages=sum(r['passed'] for r in rows),
                  observables_checked=4*len(rows), failed_cases=[r['case']['relative_folder'] for r in rows if not r['passed']],
                  raw_chunks_verified=sum(r['raw_chunks_verified'] for r in rows), by_system=by_system,
                  protocol_sha256=sha(OUT/'protocol.json'), scope=p['scope'])
    dump(OUT/'completed.json', result)
    archive_files.append(OUT/'completed.json')
    with zipfile.ZipFile(OUT/'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in dict.fromkeys(archive_files):
            name = str(path.relative_to(ROOT))
            z.write(path, name)
            manifest[name] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    dump(OUT/'archive_receipt.json', dict(sha256=sha(OUT/'audit_evidence.zip'), files=len(manifest)))
    dump(OUT/'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now(), passed=result['passed_stages']))


def launch():
    verify(read(OUT/'protocol.json'))
    assert not (OUT/'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (OUT/'worker.log').open('xb') as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=process.pid, command=command, at_utc=now())
    dump(OUT/'launch.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for action in ['test', 'register', 'launch', 'run']:
        group.add_argument('--'+action, action='store_true')
    args = parser.parse_args()
    if args.test:
        component_test()
    elif args.register:
        register()
    elif args.launch:
        launch()
    else:
        try:
            run()
        except Exception as error:
            dump(OUT/'failure.json', dict(at_utc=now(), error=repr(error)))
            raise
