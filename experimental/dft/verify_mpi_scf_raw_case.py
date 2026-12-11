"""Replay archived raw QE cases independently of the MPI worker/decoder."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from ase import units


def verify(archive):
    U = units.create_units('2006')
    prefix = 'results/qe_mpi_scf_sensitivity_20261119/'
    values = []
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
        manifest = json.loads(z.read('manifest.json'))
        assert set(z.namelist()) == set(manifest) | {'manifest.json'}
        for n, digest in manifest.items():
            assert hashlib.sha256(z.read(n)).hexdigest() == digest
        p = json.loads(z.read(prefix + 'protocol.json'))
        for case in p['cases']:
            folder = case['folder'] + '/'
            if folder + 'completed.json' not in manifest:
                continue
            row = json.loads(z.read(folder + 'completed.json'))
            assert row['exit_code'] == 0 and row['passed_decode']
            for n, digest in row['artifacts_sha256'].items():
                assert hashlib.sha256(z.read(folder + n)).hexdigest() == digest
            inp = z.read(folder + 'input.in').decode(); raw = z.read(folder + 'pw.out').decode()
            assert hashlib.sha256(inp.encode()).hexdigest() == case['input_sha256']
            assert 'JOB DONE.' in raw and not re.search(r'Error in routine|convergence NOT achieved|GPU acceleration is ACTIVE', raw)
            assert re.findall(r'Number of MPI processes:\s*(\d+)', raw) == [str(case['MPI_ranks'])]
            assert re.findall(r'Threads/MPI process:\s*(\d+)', raw) == ['1']
            assert re.findall(r'MPI processes distributed on\s+(\d+)\s+nodes', raw) == ['1']
            pools = re.findall(r'K-points division:\s*npool\s*=\s*(\d+)', raw)
            assert pools == [str(case['pools'])] or (case['pools'] == 1 and not pools)
            tree = ET.fromstring(z.read(folder + 'scratch/reference.save/data-file-schema.xml'))
            assert tree.attrib['Units'] == 'Hartree atomic units'
            out = tree.find('output'); conv = out.find('convergence_info/scf_conv')
            assert conv.findtext('convergence_achieved').strip() == 'true'
            threshold = float(re.search(r'conv_thr\s*=\s*(\S+)', inp).group(1))
            residual = 2 * float(conv.findtext('scf_error')); assert 0 <= residual <= threshold
            n = case['atoms']; structure = out.find('atomic_structure'); atoms = structure.findall('atomic_positions/atom')
            assert int(structure.attrib['nat']) == n
            assert [a.attrib['name'] for a in atoms] == case['identity']['labels']
            assert [int(a.attrib['index']) for a in atoms] == list(range(1, n + 1))
            positions = np.array([np.fromstring(a.text, sep=' ') for a in atoms]) * .529177210903
            in_positions = np.array([[float(x) for x in line.split()[1:4]] for line in inp.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:n]])
            cell = np.array([np.fromstring(a.text, sep=' ') for a in structure.findall('cell/*')]) * .529177210903
            in_cell = np.array([[float(x) for x in line.split()] for line in inp.split('CELL_PARAMETERS angstrom\n')[1].splitlines()[:3]])
            np.testing.assert_allclose(positions, in_positions, rtol=0, atol=1e-9)
            np.testing.assert_allclose(cell, in_cell, rtol=0, atol=1e-9)
            pred = dict(energy_total_eV=float(out.findtext('total_energy/etot')) * U.Hartree,
                        forces_eV_per_A=(np.fromstring(out.findtext('forces'), sep=' ').reshape(n, 3) * U.Hartree / U.Bohr).tolist(),
                        stress_tension_positive_GPa=(-np.fromstring(out.findtext('stress'), sep=' ').reshape(3, 3) * U.Hartree / U.Bohr**3 / U.GPa).tolist())
            et = float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry', raw, re.M)[-1]) * U.Ry
            forces = re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)', raw[raw.rfind('Forces acting on atoms'):], re.M)[:n]
            assert [int(r[0]) for r in forces] == list(range(1, n + 1))
            ft = np.array([[float(x) for x in r[1:]] for r in forces]) * U.Ry / U.Bohr
            st = -np.array([[float(x) for x in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]]) * U.Ry / U.Bohr**3 / U.GPa
            errors = dict(energy_total_eV=abs(et - pred['energy_total_eV']), forces_eV_per_A=float(abs(ft - pred['forces_eV_per_A']).max()), stress_tension_positive_GPa=float(abs(st - pred['stress_tension_positive_GPa']).max()))
            bounds = dict(energy_total_eV=.5e-8 * U.Ry + 2e-10, forces_eV_per_A=.5e-8 * U.Ry / U.Bohr + 1e-12, stress_tension_positive_GPa=.5e-8 * U.Ry / U.Bohr**3 / U.GPa + 1e-10)
            assert all(errors[k] <= bounds[k] for k in errors)
            if case['system'] != 'CsPbI3_black':
                moments = {}
                for line in raw[raw.rfind('HUBBARD OCCUPATIONS'):].splitlines():
                    if 'Tr[ns(' in line:
                        i = int(re.search(r'Tr\[ns\(\s*(\d+)\)', line).group(1)) - 1
                        up, down, total = map(float, line.split('=')[1].split())
                        assert abs(up + down - total) <= 3e-5
                        moments[i] = up - down
                assert set(moments) == {1, 6} and moments[1] * moments[6] < 0
                pred['hubbard_3d_moment_muB'] = [moments[i] for i in [1, 6]]
                pred['total_magnetization_muB'] = float(re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)', raw, re.M)[-1])
            assert set(pred) == set(row['decoded']['prediction'])
            for key, value in pred.items():
                assert np.isfinite(value).all()
                np.testing.assert_allclose(value, row['decoded']['prediction'][key], rtol=0, atol=1e-12)
            plans = []
            for rank in range(case['MPI_ranks']):
                receipt = json.loads(z.read(folder + f'rank_{rank:03d}.json'))
                trace_name = folder + f'plans_rank{rank:03d}.jsonl'
                trace = [json.loads(s) for s in z.read(trace_name).decode().splitlines()]
                assert receipt['rank'] == rank and receipt['size'] == case['MPI_ranks']
                expected_protocol = case['origin_protocol_sha256'] if case['reused'] else hashlib.sha256(z.read(prefix + 'protocol.json')).hexdigest()
                assert receipt['protocol_sha256'] == expected_protocol
                assert receipt['environment']['ATOMLENS_FFTW_LOG'] == '/GenSIvePFS/users/yzhding/srt/' + trace_name
                assert receipt['environment']['LD_PRELOAD'] == p['fftw_interposer'] and receipt['environment']['OMP_NUM_THREADS'] == '1'
                assert trace and all(x['original_flags'] == 0 and x['used_flags'] == 64 for x in trace)
                plans.append(dict(rank=rank, outer_plans=len(trace), trace_sha256=hashlib.sha256(z.read(trace_name)).hexdigest()))
            values.append(dict(case=case['name'], prediction=pred, residual_Ry=residual,
                               iterations=int(conv.findtext('n_scf_steps')), XML_text_differences=errors,
                               XML_text_rounding_bounds=bounds, per_rank_plans=plans,
                               raw_XML_text_geometry_and_runtime_replayed=True))
    assert values
    return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                replayed_cases=len(values), cases=values,
                scope='Raw case replay only. This does not certify all 24 threshold cases, all 276 comparisons, the original three-material panel or production capacity.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('archive', type=Path); ap.add_argument('output', type=Path)
    args = ap.parse_args(); result = verify(args.archive)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(replayed_cases=result['replayed_cases'], archive_sha256=result['archive_sha256'])))
