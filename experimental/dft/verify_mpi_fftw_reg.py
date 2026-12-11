"""Read-only independent archive/input audit, without importing the runner."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path, PurePosixPath
import argparse
import datetime
import hashlib
import io
import itertools
import json
import zipfile
from ase.io.espresso import read_fortran_namelist


def verify(archive, workspace):
    base = 'results/qe_mpi_fftw_20261119/'
    systems = ['CsPbI3_black', 'SrMnO3', 'LaMnO3']
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        assert z.testzip() is None
        for name in z.namelist():
            p = PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts
        manifest = json.loads(z.read('manifest.json'))
        assert set(z.namelist()) == set(manifest) | {'manifest.json'}
        for name, digest in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest, name
        p = json.loads(z.read(base + 'protocol.json'))
        assert p['absolute_EFS_and_moment_limit'] == 1e-7
        assert p['resources'] == dict(sequential_SCFs=1, maximum_MPI_ranks=4,
                                     OMP_threads_per_rank=1, GPUs=0, minimum_available_memory_GiB=32)
        expected = {(s, r, k, rep) for s in systems for r, k in [(1, 1), (2, 1), (2, 2), (4, 2)] for rep in [1, 2]}
        assert len(p['cases']) == 24
        assert {(c['system'], c['MPI_ranks'], c['pools'], c['repeat']) for c in p['cases']} == expected
        expected_pairs = {(s, *sorted([a['name'], b['name']])) for s in systems
                          for a, b in itertools.combinations([c for c in p['cases'] if c['system'] == s], 2)}
        actual_pairs = {(x['system'], *sorted([x['left'], x['right']])) for x in p['comparisons']}
        assert actual_pairs == expected_pairs and len(p['comparisons']) == 84
        source_names = ['diagnose_qe_mpi_fftw_20261119.py', 'qe_mpi_fftw_rank_20261119.py', 'test_qe_mpi_fftw_20261119.py']
        for name in source_names:
            data = (workspace / 'experimental/.original' / name).read_bytes()
            assert data == z.read('scripts/' + name)
            assert hashlib.sha256(data).hexdigest() == p['sources_sha256'][name]
        assert 'Ran 25 tests' in z.read(base + 'tests.txt').decode() and z.read(base + 'tests.txt').decode().rstrip().endswith('OK')
        inputs = []
        for c in p['cases']:
            old = z.read(f"results/qe_io_fftw_estimate_20261118/{c['system']}/low/input.in").decode()
            raw = z.read(c['folder'] + '/input.in')
            assert hashlib.sha256(raw).hexdigest() == c['input_sha256']
            a, ca = read_fortran_namelist(io.StringIO(old))
            b, cb = read_fortran_namelist(io.StringIO(raw.decode()))
            expected_out = '/GenSIvePFS/users/yzhding/srt/' + c['folder'] + '/scratch'
            assert b['control']['outdir'] == expected_out
            a['control']['outdir'] = expected_out
            if c['system'] == 'CsPbI3_black':
                ix = ca.index('K_POINTS automatic') + 1
                assert list(map(int, ca[ix].split())) == [1, 1, 1, 0, 0, 0]
                ca[ix] = '2 2 2  0 0 0'
            assert a == b and ca == cb
            assert list(map(int, cb[cb.index('K_POINTS automatic') + 1].split())) == [2, 2, 2, 0, 0, 0]
            nat = b['system']['nat']; ntypes = b['system']['ntyp']
            pos_start = cb.index('ATOMIC_POSITIONS angstrom') + 1
            labels = [line.split()[0] for line in cb[pos_start:pos_start + nat]]
            species_start = cb.index('ATOMIC_SPECIES') + 1
            species = [line.split()[0] for line in cb[species_start:species_start + ntypes]]
            assert labels == c['identity']['labels']
            initial = [float(b['system'].get(f'starting_magnetization({species.index(label) + 1})', 0.)) for label in labels]
            assert initial == c['identity']['initial_magnetic_moments_muB']
            magnetic = c['system'] != 'CsPbI3_black'
            assert nat == c['atoms'] == (10 if magnetic else 5)
            assert b['electrons']['conv_thr'] == (1e-18 if magnetic else 1e-10)
            assert b['electrons']['electron_maxstep'] == (600 if magnetic else 200)
            assert b['control']['disk_io'] == 'low' and b['control']['restart_mode'] == 'from_scratch'
            if magnetic:
                assert b['electrons']['startingwfc'] == 'atomic'
                assert initial[1] * initial[6] < 0
            inputs.append(dict(case=c['name'], all_namelists_and_cards_matched=True,
                               all_initial_moments_checked=True, atoms=nat,
                               kmesh=[2, 2, 2], source_Cs_mesh_changed_only_when_applicable=True))
        prior = json.loads(z.read('results/qe_mpi_pool_diagnostic_20261118_v2/completed.json'))
        assert len(prior['cases']) == 2 and not prior['all_passed']
        prior_differences = [c['comparison']['differences'] for c in prior['cases']]
        assert all(c['stress_tension_positive_GPa'] > 1e-7 for c in prior_differences)
        assert all(not c['comparison']['passed'] for c in prior['cases'])
        protocol_hash = hashlib.sha256(z.read(base + 'protocol.json')).hexdigest()
    return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), protocol_sha256=protocol_hash,
                checked_archive_members=len(manifest), checked_source_files=3,
                checked_inputs=len(inputs), registered_comparisons=len(expected_pairs),
                inputs=inputs, prior_native_failed_comparisons_retained=prior_differences,
                numerical_results_complete=False,
                scope='Independent registration/input replay. No MPI/SCF output, parallel numerical parity or production capacity is certified here.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('archive', type=Path); ap.add_argument('output', type=Path)
    args = ap.parse_args()
    result = verify(args.archive, Path(__file__).resolve().parents[2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'inputs'}))
