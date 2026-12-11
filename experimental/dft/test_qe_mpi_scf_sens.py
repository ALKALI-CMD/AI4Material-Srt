"""Reject missing controls, extra input changes and hidden comparison failures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import unittest
from unittest import mock
import zipfile
import diagnose_qe_mpi_scf_sensitivity_20261119 as p
import qe_mpi_scf_rank_20261119 as rank


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=p.ROOT
        candidates=[root/'artifacts/physical-study-20261117/qe_mpi_fftw_Cs_complete_20261119.zip',
                    root/'results/qe_mpi_fftw_audit_20261119/cs_complete_0313/evidence.zip']
        archive=next(x for x in candidates if x.exists())
        assert p.sha(archive)==p.AUDIT_ARCHIVE_SHA
        with zipfile.ZipFile(archive) as z:
            cls.before=z.read('results/qe_mpi_fftw_20261119/CsPbI3_black__r1_p1_repeat1/input.in').decode()

    def protocol(self):
        cases=p.case_matrix()
        for c in cases:
            folder=p.PARENT/c['parent_case'] if c['reused'] else p.OUT/c['name']
            c['folder']=folder.relative_to(p.ROOT).as_posix()
        return dict(cases=cases,comparisons=p.pair_matrix(cases),resources=dict(p.RESOURCES),absolute_EFS_limit=1e-7,scope='test')

    def test_all_controls_thresholds_and_pairs(self):
        x=self.protocol();p.enforce(x)
        self.assertEqual(sum(c['reused'] for c in x['cases']),8)
        self.assertEqual(sum(q['same_threshold'] for q in x['comparisons']),84)
        self.assertEqual(sum(not q['same_threshold'] for q in x['comparisons']),192)

    def test_omitted_repeat_rejected(self):
        x=self.protocol();x['cases'].pop()
        with self.assertRaises(AssertionError):p.enforce(x)

    def test_dropped_failed_control_rejected(self):
        x=self.protocol();x['cases'].pop(0)
        with self.assertRaises(AssertionError):p.enforce(x)

    def test_changed_strict_threshold_rejected(self):
        x=self.protocol();x['cases'][8]['conv_thr_Ry']=1e-12
        with self.assertRaises(AssertionError):p.enforce(x)

    def test_relaxed_EFS_limit_rejected(self):
        x=self.protocol();x['absolute_EFS_limit']=1e-5
        with self.assertRaises(AssertionError):p.enforce(x)

    def test_added_GPU_rejected(self):
        x=self.protocol();x['resources']['GPUs']=1
        with self.assertRaises(AssertionError):p.enforce(x)

    def test_pending_pair_cannot_disappear(self):
        x=self.protocol();x['comparisons'].pop()
        with self.assertRaises(AssertionError):p.enforce(x)

    def test_only_declared_namelists_change(self):
        folder=p.OUT/'fixture'
        for threshold in [1e-14,1e-18]:
            after=p.adapt_input(self.before,threshold,folder)
            p.check_input(self.before,after,threshold,folder)

    def test_changed_cutoff_rejected(self):
        folder=p.OUT/'fixture';after=p.adapt_input(self.before,1e-14,folder)
        after=after.replace('ecutwfc          = 40','ecutwfc          = 45')
        with self.assertRaises(AssertionError):p.check_input(self.before,after,1e-14,folder)

    def test_changed_geometry_rejected(self):
        folder=p.OUT/'fixture';after=p.adapt_input(self.before,1e-14,folder)
        after=after.replace('0.0230000000','0.0240000000')
        with self.assertRaises(AssertionError):p.check_input(self.before,after,1e-14,folder)

    def test_changed_kmesh_rejected(self):
        folder=p.OUT/'fixture';after=p.adapt_input(self.before,1e-14,folder)
        after=after.replace('2 2 2  0 0 0','3 3 3  0 0 0')
        with self.assertRaises(AssertionError):p.check_input(self.before,after,1e-14,folder)

    def test_wrong_original_threshold_rejected(self):
        with self.assertRaises(AssertionError):p.adapt_input(self.before.replace('1e-10','1e-9'),1e-14,p.OUT/'fixture')

    def test_storage_outside_experiment_rejected(self):
        with self.assertRaises(ValueError):p.adapt_input(self.before,1e-14,p.ROOT/'elsewhere')

    def test_rank_environment_and_wrong_world(self):
        c=self.protocol()['cases'][9]
        env={'OMPI_COMM_WORLD_RANK':'1','OMPI_COMM_WORLD_SIZE':'2','HWLOC_COMPONENTS':'x86,stop','CUDA_VISIBLE_DEVICES':'0','ATOMLENS_QE_EIGEN_FLOOR':'bad'}
        config={'fftw_interposer':'/frozen/interposer','executable':'/frozen/pw.x'}
        _,_,_,actual,_=rank.configuration(config,c,env)
        self.assertEqual(actual['CUDA_VISIBLE_DEVICES'],'')
        self.assertEqual(actual['OMP_NUM_THREADS'],'1')
        self.assertNotIn('ATOMLENS_QE_EIGEN_FLOOR',actual)
        self.assertTrue(actual['ATOMLENS_FFTW_LOG'].endswith('plans_rank001.jsonl'))
        env['OMPI_COMM_WORLD_SIZE']='4'
        with self.assertRaises(ValueError):rank.configuration(config,c,env)

    def test_failed_case_unavailable_and_other_cases_pending(self):
        x=self.protocol();names=[c['name'] for c in x['cases']]
        a={'passed_decode':False}
        b={'passed_decode':True,'decoded':{'prediction':{'energy_total_eV':0.,'forces_eV_per_A':[[0.,0.,0.]]*5,'stress_tension_positive_GPa':[[0.,0.,0.]]*3}}}
        with mock.patch.object(p,'sha',return_value='synthetic_protocol_digest'):
            s=p.summarize(x,{names[0]:a,names[1]:b})
        self.assertEqual(s['comparisons'][0]['state'],'failed_case')
        self.assertFalse(s['comparisons'][0]['available'])
        self.assertEqual(s['comparisons'][1]['state'],'pending')
        self.assertFalse(s['complete'])
        self.assertFalse(s['by_threshold']['original']['all_pairs_passed'])


if __name__=='__main__':unittest.main(verbosity=2)
