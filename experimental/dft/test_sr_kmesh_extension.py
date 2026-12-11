"""Acceptance and identity checks for the two-case Sr k-mesh extension."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import extend_sr_kmesh_20261119 as extension


def results():
    return {key:dict(passed=True,magnetic_audit={'passed':True},prediction=dict(
        energy_total_eV=0.,forces_eV_per_A=np.zeros((40,3)).tolist(),
        stress_tension_positive_GPa=np.zeros((3,3)).tolist())) for key in extension.KEYS}


def protocol():
    return dict(parent_job_keys=extension.KEYS[:10],jobs=[dict(key=key,
        level=dict(name='cut2_k5',ecutwfc_Ry=95,ecutrho_Ry=1140,kmesh=[5,5,5])) for key in extension.KEYS[10:]],
        pair_checks=copy.deepcopy(extension.PAIRS),required_final_pairs=extension.REQUIRED[:],
        thresholds=extension.LIMITS.copy(),runtime=extension.RUNTIME.copy())


class AcceptanceTests(unittest.TestCase):
    def test_full_matrix_and_comparisons(self):
        checks=extension.compare(results())
        self.assertEqual(len(checks),5)
        self.assertTrue(all(c['passed'] for c in checks.values()))
        extension.contract(protocol())

    def test_missing_original_case(self):
        r=results();r.pop('cut0_k2__coupled6')
        with self.assertRaises(ValueError):extension.compare(r)

    def test_missing_new_sentinel(self):
        r=results();r.pop('cut2_k5__coupled6')
        with self.assertRaises(ValueError):extension.compare(r)

    def test_old_failed_scf_cannot_be_omitted(self):
        r=results();r['cut0_k2__cubic']['passed']=False
        with self.assertRaises(ValueError):extension.compare(r)

    def test_magnetic_failure(self):
        r=results();r['cut2_k5__cubic']['magnetic_audit']['passed']=False
        with self.assertRaises(ValueError):extension.compare(r)

    def test_nonfinite_prediction(self):
        r=results();r['cut2_k5__cubic']['prediction']['energy_total_eV']=float('nan')
        with self.assertRaises(ValueError):extension.compare(r)

    def test_wrong_force_coverage(self):
        r=results();r['cut2_k5__coupled6']['prediction']['forces_eV_per_A'].pop()
        with self.assertRaises(ValueError):extension.compare(r)

    def test_relative_energy_is_required(self):
        r=results()
        r['cut2_k5__cubic']['prediction']['energy_total_eV']=.016
        r['cut2_k5__coupled6']['prediction']['energy_total_eV']=-.016
        c=extension.compare(r)['cut2_k4__cut2_k5']
        self.assertTrue(all(v['absolute_energy_eV_per_atom']<.001 for v in c['sentinels'].values()))
        self.assertAlmostEqual(c['relative_energy_change_eV_per_atom'],.0008)
        self.assertFalse(c['passed'])

    def test_force_failure_in_second_sentinel(self):
        r=results();r['cut2_k5__coupled6']['prediction']['forces_eV_per_A'][39][2]=.01001
        self.assertFalse(extension.compare(r)['cut2_k4__cut2_k5']['passed'])

    def test_historical_failure_retained_after_extension(self):
        r=results()
        for level in ['cut2_k4','cut2_k5']:
            for sentinel in extension.SENTINELS:r[level+'__'+sentinel]['prediction']['energy_total_eV']=-.08
        c=extension.compare(r)
        self.assertFalse(c['cut2_k3__cut2_k4']['passed'])
        self.assertTrue(all(c[k]['passed'] for k in extension.REQUIRED))

    def test_no_threshold_relaxation(self):
        p=protocol();p['thresholds']['stress_max_component_GPa']=.06
        with self.assertRaises(ValueError):extension.contract(p)

    def test_no_original_case_or_comparison_reduction(self):
        for field in ['parent_job_keys','pair_checks','required_final_pairs']:
            p=protocol();p[field].pop()
            with self.assertRaises(ValueError):extension.contract(p)

    def test_no_other_grid_or_parallel_layout(self):
        p=protocol();p['jobs'][0]['level']['kmesh']=[4,4,4]
        with self.assertRaises(ValueError):extension.contract(p)
        p=protocol();p['runtime']['maximum_concurrent_new_SCFs']=2
        with self.assertRaises(ValueError):extension.contract(p)


class InputTests(unittest.TestCase):
    source=Path('/project/old');destination=Path('/project/new')

    def text(self):
        return (f"outdir = '{self.source / 'scratch'}'\nrestart_mode = 'from_scratch'\n"
                "conv_thr = 1e-9\necutwfc = 95\nK_POINTS automatic\n4 4 4  0 0 0\n"
                "ATOMIC_POSITIONS angstrom\nMn 0 0 0\n")

    def test_only_grid_and_output_change(self):
        old=self.text();new=extension.adapted_input(old,self.source,self.destination)
        expected=old.replace(str(self.source/'scratch'),str(self.destination/'scratch')).replace('4 4 4  0 0 0','5 5 5  0 0 0')
        self.assertEqual(new,expected)

    def test_ambiguous_grid_or_directory_rejected(self):
        for suffix in ['K_POINTS automatic\n4 4 4  0 0 0\n',f"outdir = '{self.source / 'scratch'}'\n"]:
            with self.assertRaises(ValueError):extension.adapted_input(self.text()+suffix,self.source,self.destination)

    def test_restart_state_and_wrong_mesh_rejected(self):
        for old in [self.text().replace("'from_scratch'","'restart'"),self.text().replace('4 4 4  0 0 0','3 3 3  0 0 0')]:
            with self.assertRaises(ValueError):extension.adapted_input(old,self.source,self.destination)


class IdentityTests(unittest.TestCase):
    def test_actual_identity_requires_start_and_command(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);p=base/'123';p.mkdir()
            fields=['S']+['0']*18+['9001']
            (p/'stat').write_text('123 (worker name) '+' '.join(fields))
            (p/'cmdline').write_bytes(b'python\0worker.py\0')
            with patch.object(extension,'Path',side_effect=lambda value:base if value=='/proc' else Path(value)):
                handle=dict(pid=123,start_ticks=9001,command=['python','worker.py'])
                self.assertTrue(extension.actual(handle))
                self.assertFalse(extension.actual(dict(handle,start_ticks=9002)))
                self.assertFalse(extension.actual(dict(handle,command=['python','another.py'])))
                self.assertFalse(extension.actual(dict(handle,pid=999)))
                fields[0]='Z';(p/'stat').write_text('123 (worker name) '+' '.join(fields))
                self.assertFalse(extension.actual(handle))


if __name__=='__main__':unittest.main()
