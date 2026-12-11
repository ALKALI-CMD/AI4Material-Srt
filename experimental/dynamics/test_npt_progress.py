"""Reject seed, weight, geometry and completeness errors in the new focus reader."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import hashlib
import json
import unittest
from unittest.mock import patch
import zipfile
import verify_npt_progress_20261119 as v

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_NAME = 'npt_progress_snapshot_20261119_la_efs_three_seeds.zip'
SHA = '5625e836c7e501fe755488e8571afe37efffb6bc75a943c34c5ff577aac67596'
MODELS = ['frozen_mace', 'frozen_chgnet', 'efs_seed17', 'efs_seed29', 'efs_seed43']


class FocusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = next(p for p in [ROOT / 'artifacts/physical-study-20261117' / ARCHIVE_NAME,
                                      ROOT / 'results' / ARCHIVE_NAME] if p.exists())
        assert hashlib.sha256(cls.archive.read_bytes()).hexdigest() == SHA
        with zipfile.ZipFile(cls.archive) as z:
            cls.data = {n: json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}

    def job(self, data):
        key = 'velocity_replicates__LaMnO3__efs_seed43'
        group = data[data[v.frozen.PANEL + '/coverage.json']['groups'][key]['path']]
        jobs = {j['key']: j for j in data[v.frozen.MD + '/protocol.json']['jobs']}
        return next(jobs[k] for k in group['group']['jobs'] if jobs[k]['velocity_seed'] == 73)

    def reject_change(self, change):
        data = copy.deepcopy(self.data)
        change(self.job(data))
        with self.assertRaises(AssertionError):
            v.select_groups(data, ['LaMnO3'], MODELS)

    def test_all_three_training_seeds(self):
        rows = v.select_groups(self.data, ['LaMnO3'], MODELS)
        self.assertEqual([r['training_run']['seed'] for r in rows], [None, None, 17, 29, 43])

    def test_full_plan_not_replaced_by_focus(self):
        r = v.verify(self.archive, SHA, ['LaMnO3'], MODELS)
        self.assertEqual(r['independently_checked_groups'], 14)
        self.assertEqual(len(r['all_group_summaries']), 14)
        self.assertEqual(len(r['capture']['pending_groups']), 49)
        self.assertEqual(r['selected_stages'], 105)

    def test_missing_seed43_group_rejected(self):
        data = copy.deepcopy(self.data)
        del data[v.frozen.PANEL + '/coverage.json']['groups']['velocity_replicates__LaMnO3__efs_seed43']
        with self.assertRaises(AssertionError):
            v.select_groups(data, ['LaMnO3'], MODELS)

    def test_duplicate_requested_model_rejected(self):
        with self.assertRaises(AssertionError):
            v.select_groups(self.data, ['LaMnO3'], MODELS + ['efs_seed43'])

    def test_checkpoint_change_rejected(self):
        self.reject_change(lambda j: j['run'].update(best_checkpoint_sha256='0' * 64))

    def test_wrong_training_seed_rejected(self):
        self.reject_change(lambda j: j['run'].update(seed=17))

    def test_duplicate_velocity_seed_rejected(self):
        self.reject_change(lambda j: j.update(velocity_seed=37))

    def test_initial_geometry_change_rejected(self):
        self.reject_change(lambda j: j.update(structure_sha256='0' * 64))

    def test_atom_count_change_rejected(self):
        self.reject_change(lambda j: j.update(n_atoms=160))

    def test_duration_change_rejected(self):
        self.reject_change(lambda j: j['stages'][0].update(duration_ps=10.))

    def test_snapshot_name_restored_when_parent_raises(self):
        original = v.frozen.NAME
        def fail_inside_parent(*args):
            self.assertEqual(v.frozen.NAME, 'npt_progress_snapshot_20261119_la_efs_three_seeds')
            raise RuntimeError('injected parent failure')
        with patch.object(v.frozen, 'verify', side_effect=fail_inside_parent):
            with self.assertRaises(RuntimeError):
                v.verify(self.archive, SHA, ['LaMnO3'], MODELS)
        self.assertEqual(v.frozen.NAME, original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
