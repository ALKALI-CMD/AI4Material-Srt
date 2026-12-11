"""Check fixed-checkpoint and initial-state contracts across velocity seeds."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import json
import unittest
import zipfile
import verify_npt_two_materials_two_seeds_20261119 as v

ROOT=Path(__file__).resolve().parents[2]


class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive=next(p for p in [ROOT/'artifacts/physical-study-20261117/npt_two_materials_two_seeds_snapshot_20261119.zip',
            ROOT/'results/npt_two_materials_two_seeds_snapshot_20261119.zip'] if p.exists())
        assert v.sha(cls.archive.read_bytes())=='1ce1e834a7b1a064a1b0eb05572b541feb96e0b9d63ffa1330f23a7e82cef206'
        with zipfile.ZipFile(cls.archive) as z:cls.data={n:json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}
        cls.key='velocity_replicates__SrMnO3__efs_seed29'

    def changed_job(self,data):
        cov=data[v.prior.PANEL+'/coverage.json'];g=data[cov['groups'][self.key]['path']]
        jobs={j['key']:j for j in data[v.prior.MD+'/protocol.json']['jobs']}
        return next(jobs[j] for j in g['group']['jobs'] if jobs[j]['velocity_seed']==73)

    def test_complete_eight_groups(self):
        self.assertEqual(len(v.select_groups(self.data)),8)

    def test_missing_second_material_seed_rejected(self):
        d=copy.deepcopy(self.data);del d[v.prior.PANEL+'/coverage.json']['groups'][self.key]
        with self.assertRaises(AssertionError):v.select_groups(d)

    def test_different_checkpoint_across_velocities_rejected(self):
        d=copy.deepcopy(self.data);self.changed_job(d)['run']['best_checkpoint_sha256']='0'*64
        with self.assertRaises(AssertionError):v.select_groups(d)

    def test_duplicate_initial_velocity_rejected(self):
        d=copy.deepcopy(self.data);self.changed_job(d)['velocity_seed']=37
        with self.assertRaises(AssertionError):v.select_groups(d)

    def test_different_initial_geometry_rejected(self):
        d=copy.deepcopy(self.data);self.changed_job(d)['structure_sha256']='0'*64
        with self.assertRaises(AssertionError):v.select_groups(d)

    def test_changed_stage_duration_rejected(self):
        d=copy.deepcopy(self.data);self.changed_job(d)['stages'][0]['duration_ps']=10.
        with self.assertRaises(AssertionError):v.select_groups(d)

    def test_parent_snapshot_name_restored_on_failure(self):
        old=v.prior.NAME
        with self.assertRaises(AssertionError):v.verify(self.archive,'0'*64)
        self.assertEqual(v.prior.NAME,old)


if __name__=='__main__':unittest.main(verbosity=2)
