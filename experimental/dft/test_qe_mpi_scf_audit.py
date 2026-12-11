"""Scientific failure-state and all-component comparison checks."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import json
import unittest
import zipfile
import audit_qe_mpi_scf_sensitivity_20261119 as a


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths=[a.ROOT/'artifacts/physical-study-20261117/qe_mpi_scf_sensitivity_registration_20261119.zip',
               a.ROOT/'results/qe_mpi_scf_sensitivity_20261119/registration_evidence.zip']
        with zipfile.ZipFile(next(p for p in paths if p.exists())) as z:
            cls.p=json.loads(z.read(a.PREFIX+'protocol.json'))

    def good(self):
        return {'state':'independently_replayed','value':{'prediction':{
            'energy_total_eV':0.,'forces_eV_per_A':[[0.,0.,0.] for _ in range(5)],
            'stress_tension_positive_GPa':[[0.,0.,0.] for _ in range(3)]}}}

    def pair(self,left,right,terminal=False):
        names=[c['name'] for c in self.p['cases']]
        return a.comparisons(self.p,{names[0]:left,names[1]:right},terminal)

    def test_full_matrix_pending_retained(self):
        r=a.comparisons(self.p,{},False)
        self.assertEqual(len(r['comparisons']),276)
        self.assertTrue(all(x['passed'] is None for x in r['comparisons']))
        self.assertEqual(r['cross_threshold_counts'],{'pending':192})

    def test_terminal_missing_is_unavailable(self):
        r=a.comparisons(self.p,{},True)
        self.assertTrue(all(x['state']=='missing_after_worker_terminal' and x['passed'] is False for x in r['comparisons']))

    def test_failed_case_is_not_replayed_success(self):
        r=self.pair({'state':'driver_failed_not_independently_decoded'},self.good())
        self.assertEqual(r['comparisons'][0]['state'],'unavailable_failed_case')
        self.assertEqual(r['independently_replayed_cases'],1)

    def test_last_force_component_is_checked(self):
        b=self.good();b['value']['prediction']['forces_eV_per_A'][4][2]=1e-6
        r=self.pair(self.good(),b)['comparisons'][0]
        self.assertFalse(r['passed']);self.assertEqual(r['differences']['forces_eV_per_A'],1e-6)

    def test_total_energy_not_divided_by_atoms(self):
        b=self.good();b['value']['prediction']['energy_total_eV']=2e-7
        self.assertFalse(self.pair(self.good(),b)['comparisons'][0]['passed'])

    def test_nan_is_rejected(self):
        b=self.good();b['value']['prediction']['stress_tension_positive_GPa'][2][2]=float('nan')
        with self.assertRaises(AssertionError):self.pair(self.good(),b)

    def test_omitted_stress_component_is_rejected(self):
        b=self.good();b['value']['prediction']['stress_tension_positive_GPa'].pop()
        with self.assertRaises(AssertionError):self.pair(self.good(),b)


if __name__=='__main__':unittest.main(verbosity=2)
