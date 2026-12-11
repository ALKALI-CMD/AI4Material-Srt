"""Verify full coverage, failed/missing states and actual archived raw replay."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import json
import unittest
import zipfile
import numpy as np
import audit_qe_mpi_fftw_panel_20261119 as m

ROOT = Path(__file__).resolve().parents[2]


def source():
    paths = [ROOT / 'artifacts/physical-study-20261117/qe_mpi_fftw_first_parallel_pair_20261119.zip',
             ROOT / 'results/qe_mpi_fftw_20261119/first_parallel_pair_evidence.zip']
    path = next(p for p in paths if p.exists())
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read('manifest.json'))
        data = {n: z.read(n) for n in manifest}
    return data, json.loads(data[m.PREFIX + 'protocol.json'])


def synthetic_cases(p):
    cases = {}
    for c in p['cases']:
        a = dict(energy_total_eV=-10., forces_eV_per_A=np.zeros((c['atoms'], 3)).tolist(),
                 stress_tension_positive_GPa=np.zeros((3, 3)).tolist())
        if c['system'] != 'CsPbI3_black':
            a.update(hubbard_3d_moment_muB=[3., -3.], total_magnetization_muB=0.)
        cases[c['name']] = dict(state='independently_replayed', value=dict(prediction=a))
    return cases


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.files, self.p = source()

    def test_complete_contract(self):
        m.contract(self.p)

    def test_omitted_material_rejected(self):
        self.p['cases'] = [c for c in self.p['cases'] if c['system'] != 'LaMnO3']
        with self.assertRaises(ValueError): m.contract(self.p)

    def test_duplicate_pair_rejected(self):
        self.p['comparisons'][1] = self.p['comparisons'][0]
        with self.assertRaises(ValueError): m.contract(self.p)

    def test_relaxed_limit_rejected(self):
        self.p['absolute_EFS_and_moment_limit'] = 1e-6
        with self.assertRaises(ValueError): m.contract(self.p)

    def test_full_success_requires_all_84(self):
        result = m.reduce(self.p, synthetic_cases(self.p), True)
        self.assertTrue(result['numerical_panel_passed'])
        self.assertEqual(len(result['comparisons']), 84)
        for s in m.SYSTEMS:
            self.assertEqual(result['comparison_counts_by_material_and_kind'][s]['same_layout_repeat']['passed'], 4)
            self.assertEqual(result['comparison_counts_by_material_and_kind'][s]['cross_layout']['passed'], 24)

    def test_partial_success_is_not_complete(self):
        cases = synthetic_cases(self.p); del cases[self.p['cases'][-1]['name']]
        result = m.reduce(self.p, cases, False)
        self.assertFalse(result['numerical_panel_passed'])
        self.assertEqual(sum(c['state'] == 'pending' for c in result['comparisons']), 7)

    def test_terminal_missing_is_not_pending_or_success(self):
        cases = synthetic_cases(self.p); del cases[self.p['cases'][-1]['name']]
        result = m.reduce(self.p, cases, True)
        missing = [c for c in result['comparisons'] if c['state'] == 'missing_after_worker_terminal']
        self.assertEqual(len(missing), 7)
        self.assertTrue(all(c['passed'] is False for c in missing))

    def test_failed_driver_makes_pairs_unavailable(self):
        cases = synthetic_cases(self.p); cases[self.p['cases'][-1]['name']] = dict(state='driver_failure_retained')
        result = m.reduce(self.p, cases, False)
        self.assertFalse(result['numerical_panel_passed'])
        self.assertEqual(sum(c['state'] == 'unavailable_failed_case' for c in result['comparisons']), 7)

    def test_force_and_magnetic_fields_not_omitted(self):
        cases = synthetic_cases(self.p); c = cases[self.p['cases'][-1]['name']]
        c['value']['prediction']['hubbard_3d_moment_muB'][1] = -2.9
        result = m.reduce(self.p, cases, True)
        self.assertEqual(sum(v['passed'] is False for v in result['comparisons']), 7)
        c['value']['prediction']['hubbard_3d_moment_muB'][1] = -3.
        c['value']['prediction']['forces_eV_per_A'][-1][-1] = 2e-7
        self.assertFalse(m.reduce(self.p, cases, True)['numerical_panel_passed'])

    def test_nan_is_rejected(self):
        cases = synthetic_cases(self.p); a = cases[self.p['cases'][0]['name']]['value']['prediction']
        a['energy_total_eV'] = float('nan')
        with self.assertRaises(ValueError): m.difference(a, a, 'CsPbI3_black')

    def test_actual_two_raw_cases_and_failed_pair_replayed(self):
        result = m.audit(self.files, False)
        self.assertEqual(result['independently_replayed_cases'], 2)
        compared = [c for c in result['comparisons'] if c['available']]
        self.assertEqual(len(compared), 1); self.assertFalse(compared[0]['passed'])
        self.assertAlmostEqual(compared[0]['differences']['forces_eV_per_A'], 1.1476210252717427e-5, places=16)
        self.assertEqual(sum(c['state'] == 'pending' for c in result['comparisons']), 83)

    def test_missing_rank_trace_is_preserved_as_failed_replay(self):
        name = m.PREFIX + 'CsPbI3_black__r2_p1_repeat1/plans_rank001.jsonl'
        del self.files[name]
        result = m.audit(self.files, False)
        self.assertEqual(result['independently_replayed_cases'], 1)
        self.assertEqual(result['cases']['CsPbI3_black__r2_p1_repeat1']['state'], 'independent_replay_failed')

    def test_driver_failure_not_relabeled_as_independently_decoded(self):
        key = m.PREFIX + 'CsPbI3_black__r2_p1_repeat1/completed.json'
        row = json.loads(self.files[key]); row.update(exit_code=1, passed_decode=False, error='synthetic failure fixture')
        self.files[key] = json.dumps(row).encode()
        result = m.audit(self.files, False)
        self.assertEqual(result['cases']['CsPbI3_black__r2_p1_repeat1']['state'], 'driver_failure_retained')
        self.assertFalse(result['all_pairs_available'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
