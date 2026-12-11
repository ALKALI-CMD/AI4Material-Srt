"""Protect grid coverage and the independent convergence gate against shortcuts."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import os
from pathlib import Path
import unittest

import numpy as np
from distortion_paths import make_path
from qe_distortion_grid import make_jobs, independent_convergence_checks, live_receipt
from qe_distortion_convergence import THRESHOLDS


class GridTests(unittest.TestCase):
    def test_exact_zero_reuse_preserves_all_signed_mode_points(self):
        grid = dict(rotation_degrees=[-12., -6., 0., 6., 12.], Q2_A=[-.4, -.2, 0., .2, .4])
        structures = {}
        for mode in ['M_z', 'R_z', 'R_xy_M_z', 'Q2_xy']:
            structures[mode] = []
            for a in grid['Q2_A' if mode == 'Q2_xy' else 'rotation_degrees']:
                atoms, _ = make_path('LaMnO3', 64., mode, a)
                structures[mode].append(dict(amplitude=a, numbers=atoms.numbers.tolist(),
                    cell_A=atoms.cell.array.tolist(), positions_A=atoms.positions.tolist()))
        jobs = make_jobs(structures, grid)
        self.assertEqual(len(jobs), 17)
        self.assertEqual(sum(len(j['aliases']) for j in jobs), 20)
        zero = [j for j in jobs if len(j['aliases']) == 4]
        self.assertEqual(len(zero), 1)
        self.assertTrue(all(a['amplitude'] == 0 for a in zero[0]['aliases']))
        for mode in structures:
            actual = sorted(a['amplitude'] for j in jobs for a in j['aliases'] if a['mode'] == mode)
            self.assertEqual(actual, grid['Q2_A' if mode == 'Q2_xy' else 'rotation_degrees'])
        missing = copy.deepcopy(structures); missing['Q2_xy'].pop(0)
        with self.assertRaises(ValueError): make_jobs(missing, grid)

    def convergence_fixture(self):
        levels = ['cut0_k2', 'cut1_k2', 'cut2_k2', 'cut2_k3', 'cut2_k4']
        results = {}
        for level in levels:
            for sentinel in ['cubic', 'coupled6']:
                results[level + '__' + sentinel] = dict(magnetic_audit=dict(passed=True),
                    prediction=dict(energy_total_eV=-100. if sentinel == 'cubic' else -100.2,
                        forces_eV_per_A=np.zeros((40, 3)).tolist(), stress_tension_positive_GPa=np.zeros((3, 3)).tolist()))
        protocol = dict(thresholds=THRESHOLDS, pair_checks=list(zip(levels[:-1], levels[1:])))
        return results, protocol

    def test_each_energy_force_stress_gate_and_relative_energy_are_required(self):
        base, protocol = self.convergence_fixture()
        self.assertTrue(all(v['passed'] for v in independent_convergence_checks(base, protocol).values()))
        for corrupted in ['absolute_energy', 'relative_energy', 'force', 'stress']:
            results = copy.deepcopy(base)
            row = results['cut2_k4__coupled6']['prediction']
            if corrupted == 'absolute_energy':
                row['energy_total_eV'] += .0404
                results['cut2_k4__cubic']['prediction']['energy_total_eV'] += .0404
            elif corrupted == 'relative_energy':
                # This passes the 1 meV/atom absolute gate but fails the
                # separate 0.5 meV/atom relative-energy requirement.
                row['energy_total_eV'] += .024
            elif corrupted == 'force': row['forces_eV_per_A'][11][2] = .0101
            else: row['stress_tension_positive_GPa'][1][1] = .0501
            with self.assertRaises(ValueError, msg=corrupted):
                independent_convergence_checks(results, protocol)

    def test_failed_magnetism_missing_cases_and_coarse_settings(self):
        base, protocol = self.convergence_fixture()
        bad = copy.deepcopy(base); bad['cut1_k2__cubic']['magnetic_audit']['passed'] = False
        with self.assertRaises(ValueError): independent_convergence_checks(bad, protocol)
        missing = copy.deepcopy(base); del missing['cut2_k4__cubic']
        with self.assertRaises((ValueError, KeyError)): independent_convergence_checks(missing, protocol)
        # A failed *coarse* comparison need not invalidate the two verified
        # finest comparisons; the original protocol explicitly permits this.
        coarse = copy.deepcopy(base); coarse['cut0_k2__cubic']['prediction']['energy_total_eV'] += 1.
        checks = independent_convergence_checks(coarse, protocol)
        self.assertFalse(checks['cut0_k2__cut1_k2']['passed'])
        self.assertTrue(checks['cut1_k2__cut2_k2']['passed'])
        self.assertTrue(checks['cut2_k3__cut2_k4']['passed'])

    @unittest.skipUnless(Path('/proc/self/cmdline').exists(), 'Linux process evidence required')
    def test_receipt_requires_current_pid_and_exact_command(self):
        command = Path('/proc/self/cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        self.assertTrue(live_receipt(dict(pid=os.getpid(), command=command)))
        self.assertFalse(live_receipt(dict(pid=os.getpid(), command=command + ['--different-system'])))


if __name__ == '__main__': unittest.main()
