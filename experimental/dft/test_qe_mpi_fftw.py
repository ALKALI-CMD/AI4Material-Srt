"""Contract and failure tests for the new parallel numerical diagnostic."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import diagnose_qe_mpi_fftw_20261119 as m
import qe_mpi_fftw_rank_20261119 as rank


def protocol():
    cases = m.case_matrix()
    for c in cases:
        c['folder'] = str((m.OUT / c['name']).relative_to(m.ROOT))
    return dict(cases=cases, comparisons=m.pair_matrix(cases),
                absolute_EFS_and_moment_limit=1e-7, resources=copy.deepcopy(m.RESOURCES),
                fftw_interposer='/frozen/trace.so', executable='/frozen/pw.x', scope='test fixture')


def prediction(system):
    n = 5 if system == m.SYSTEMS[0] else 10
    p = dict(energy_total_eV=-100., forces_eV_per_A=np.zeros((n, 3)).tolist(),
             stress_tension_positive_GPa=np.zeros((3, 3)).tolist())
    if n == 10:
        p.update(hubbard_3d_moment_muB=[3., -3.], total_magnetization_muB=0.)
    return p


def header(ranks=2, pools=2):
    return (f'Number of MPI processes: {ranks}\nThreads/MPI process: 1\n'
            f'MPI processes distributed on 1 nodes\n' +
            (f'K-points division: npool = {pools}\n' if pools > 1 else '') + 'JOB DONE.\n')


def sample_input(system):
    magnetic = system != m.SYSTEMS[0]
    return ("&CONTROL\n calculation='scf'\n outdir='/old/scratch'\n restart_mode='from_scratch'\n disk_io='low'\n/\n"
            "&SYSTEM\n nat=5\n ecutwfc=65\n/\n&ELECTRONS\n" +
            (" startingwfc='atomic'\n conv_thr=1e-18\n electron_maxstep=600\n" if magnetic else
             " conv_thr=1e-10\n electron_maxstep=200\n") +
            "/\nK_POINTS automatic\n" + ('2 2 2  0 0 0' if magnetic else '1 1 1  0 0 0') +
            '\nATOMIC_POSITIONS angstrom\nMn 0 0 0\nMn1 1 1 1\nHUBBARD (ortho-atomic)\nU Mn-3d 3.0\n')


class MatrixTests(unittest.TestCase):
    def test_full_matrix(self):
        p = protocol(); m.enforce(p)
        self.assertEqual(len(p['cases']), 24)
        self.assertEqual(len(p['comparisons']), 84)
        for s in m.SYSTEMS:
            self.assertEqual(sum(c['system'] == s for c in p['cases']), 8)
            self.assertEqual(sum(c['system'] == s for c in p['comparisons']), 28)

    def test_reject_missing_case(self):
        p = protocol(); p['cases'].pop()
        with self.assertRaises(ValueError): m.enforce(p)

    def test_reject_duplicate_case(self):
        p = protocol(); p['cases'][1] = p['cases'][0]
        with self.assertRaises(ValueError): m.enforce(p)

    def test_reject_missing_pair(self):
        p = protocol(); p['comparisons'].pop()
        with self.assertRaises(ValueError): m.enforce(p)

    def test_reject_relaxed_threshold(self):
        p = protocol(); p['absolute_EFS_and_moment_limit'] = 1e-6
        with self.assertRaises(ValueError): m.enforce(p)

    def test_reject_added_resources(self):
        p = protocol(); p['resources']['GPUs'] = 1
        with self.assertRaises(ValueError): m.enforce(p)

    def test_reject_path_escape(self):
        p = protocol(); p['cases'][0]['folder'] = '../escaped'
        with self.assertRaises(ValueError): m.enforce(p)


class InputTests(unittest.TestCase):
    def test_all_materials_full_namelist_card_compare(self):
        for s in m.SYSTEMS:
            before = sample_input(s); folder = m.OUT / 'test'
            after = m.adapt_input(before, s, folder)
            self.assertTrue(m.independent_input_check(before, after, s, folder)['all_namelists_and_cards_checked'])
            self.assertIn('2 2 2  0 0 0', after)

    def test_reject_changed_cutoff(self):
        before = sample_input('SrMnO3'); folder = m.OUT / 'test'
        after = m.adapt_input(before, 'SrMnO3', folder).replace('ecutwfc=65', 'ecutwfc=80')
        with self.assertRaises(ValueError): m.independent_input_check(before, after, 'SrMnO3', folder)

    def test_reject_changed_magnetic_label(self):
        before = sample_input('SrMnO3'); folder = m.OUT / 'test'
        after = m.adapt_input(before, 'SrMnO3', folder).replace('Mn1 1 1 1', 'Mn 1 1 1')
        with self.assertRaises(ValueError): m.independent_input_check(before, after, 'SrMnO3', folder)

    def test_reject_wrong_source_mesh(self):
        with self.assertRaises(ValueError): m.adapt_input(sample_input('CsPbI3_black').replace('1 1 1  0 0 0', '3 3 3  0 0 0'), 'CsPbI3_black', m.OUT / 'test')

    def test_reject_ambiguous_outdir(self):
        with self.assertRaises(ValueError): m.adapt_input(sample_input('SrMnO3') + "outdir='/again'\n", 'SrMnO3', m.OUT / 'test')


class RuntimeTests(unittest.TestCase):
    def test_all_actual_layout_headers(self):
        for r, p in m.LAYOUTS:
            self.assertEqual(m.parse_header(header(r, p), dict(MPI_ranks=r, pools=p))['actual_MPI_ranks'], r)

    def test_reject_wrong_processes_threads_or_nodes(self):
        c = dict(MPI_ranks=2, pools=2)
        for old, new in [('processes: 2', 'processes: 4'), ('process: 1', 'process: 2'), ('on 1 nodes', 'on 2 nodes')]:
            with self.assertRaises(ValueError): m.parse_header(header().replace(old, new), c)

    def test_reject_missing_pool_banner(self):
        with self.assertRaises(ValueError): m.parse_header(header(2, 1), dict(MPI_ranks=2, pools=2))

    def test_reject_unfinished_and_fatal(self):
        for raw in [header().replace('JOB DONE.', ''), header() + 'Error in routine c_bands', header() + 'convergence NOT achieved']:
            with self.assertRaises(ValueError): m.parse_header(raw, dict(MPI_ranks=2, pools=2))

    def test_reject_absent_or_native_plans(self):
        for rows in [[], [dict(original_flags=0, used_flags=0)], [dict(used_flags=64)]]:
            with self.assertRaises(ValueError): m.trace_summary(rows)

    def test_plan_hash_ignores_only_memory_alignment(self):
        a = dict(original_flags=0, used_flags=64, n=32, in_alignment_mod64=0)
        b = dict(a, in_alignment_mod64=16)
        self.assertEqual(m.trace_summary([a]), m.trace_summary([b]))
        self.assertNotEqual(m.trace_summary([a]), m.trace_summary([dict(a, n=64)]))

    def test_separate_trace_every_rank(self):
        p = protocol(); c = next(c for c in p['cases'] if c['MPI_ranks'] == 4)
        traces = []
        for i in range(4):
            _, _, _, env, command = rank.configuration(p, c, dict(OMPI_COMM_WORLD_RANK=str(i), OMPI_COMM_WORLD_SIZE='4', OMP_NUM_THREADS='8', LD_PRELOAD='old', ATOMLENS_QE_EIGEN_FLOOR='1e-15'))
            traces.append(env['ATOMLENS_FFTW_LOG'])
            self.assertEqual(env['OMP_NUM_THREADS'], '1')
            self.assertEqual(env['LD_PRELOAD'], '/frozen/trace.so')
            self.assertNotIn('ATOMLENS_QE_EIGEN_FLOOR', env)
            self.assertEqual(command[1:3], ['-nk', '2'])
        self.assertEqual(len(set(traces)), 4)

    def test_rank_world_mismatch(self):
        p = protocol(); c = p['cases'][0]
        with self.assertRaises(ValueError): rank.configuration(p, c, dict(OMPI_COMM_WORLD_RANK='0', OMPI_COMM_WORLD_SIZE='4'))


class ComparisonTests(unittest.TestCase):
    def test_every_full_array_checked(self):
        for s in m.SYSTEMS:
            a = prediction(s); b = copy.deepcopy(a)
            self.assertTrue(m.compare_predictions(a, b, s)['passed'])
            b['stress_tension_positive_GPa'][2][2] = 1.01e-7
            self.assertFalse(m.compare_predictions(a, b, s)['passed'])

    def test_moment_failure_preserved(self):
        a = prediction('SrMnO3'); b = copy.deepcopy(a); b['hubbard_3d_moment_muB'][1] += 1e-5
        self.assertFalse(m.compare_predictions(a, b, 'SrMnO3')['passed'])

    def test_nan_missing_shape_rejected(self):
        a = prediction('LaMnO3')
        for key, value in [('energy_total_eV', float('nan')), ('forces_eV_per_A', [[0, 0, 0]])]:
            b = copy.deepcopy(a); b[key] = value
            with self.assertRaises(ValueError): m.compare_predictions(a, b, 'LaMnO3')
        b = copy.deepcopy(a); del b['hubbard_3d_moment_muB']
        with self.assertRaises(ValueError): m.compare_predictions(a, b, 'LaMnO3')

    @patch.object(m, 'sha', return_value='test-only-hash')
    def test_failed_and_pending_pairs_not_success(self, _):
        p = protocol(); rows = {p['cases'][0]['name']: dict(passed_decode=False)}
        result = m.summarize(p, rows)
        self.assertFalse(result['complete']); self.assertFalse(result['passed'])
        self.assertEqual(len(result['comparisons']), 84)
        rows[p['cases'][1]['name']] = dict(passed_decode=True, decoded=dict(prediction=prediction(m.SYSTEMS[0])))
        result = m.summarize(p, rows)
        self.assertEqual(sum(c['state'] == 'failed_case' for c in result['comparisons']), 1)

    @patch.object(m, 'sha', return_value='test-only-hash')
    def test_all_84_required_even_when_every_other_pair_passes(self, _):
        p = protocol(); rows = {c['name']: dict(passed_decode=True, decoded=dict(prediction=prediction(c['system']))) for c in p['cases']}
        self.assertTrue(m.summarize(p, rows)['passed'])
        rows[p['cases'][-1]['name']]['decoded']['prediction']['stress_tension_positive_GPa'][0][0] = 2e-7
        result = m.summarize(p, rows)
        self.assertFalse(result['passed'])
        self.assertEqual(sum(not c['passed'] for c in result['comparisons']), 7)


if __name__ == '__main__':
    unittest.main(verbosity=2)
